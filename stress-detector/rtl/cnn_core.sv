// Stress-detector CNN inference core: conv3x3 -> ReLU/requant -> maxpool2x2 -> FC -> argmax.
//
// One multiply-accumulate per clock cycle (a single DSP slice), fully
// sequential. Bit-exact with reference/cnn_ref.py.
//
// Usage:
//   1. Write the IMG*IMG grayscale pixels (uint8, row-major) through img_we/img_addr/img_data.
//   2. Pulse `start` for one cycle while `busy` is low.
//   3. `done` pulses when `class_out` (0 = not stressed, 1 = stressed) is valid.
//
// Latency (cycles after `start` is sampled until `done`):
//   C_OUT*P*P*4*(K*K+4)  conv/pool   +   N_CLASSES*(N_FEAT+4)  FC   +   1
//   = 114,273 cycles for the default sizes (2.3 ms at 50 MHz).
//
// The multiply-accumulate is pipelined so that it meets timing:
//   counters -> [1] read address -> [2] memory data -> [3] product -> [4] acc
// Memory reads are registered, so the large memories map to block RAM. After the
// last MAC of a sum, the DRAIN state waits 3 cycles for the pipeline to empty.
module cnn_core #(
    parameter int IMG       = 48,
    parameter int K         = 3,
    parameter int C_OUT     = 4,
    parameter int N_CLASSES = 2,
    parameter int SHIFT     = 8,
    parameter     W_CONV_FILE = "vectors/w_conv.hex",  // C_OUT*K*K int8,  [c][ky][kx]
    parameter     B_CONV_FILE = "vectors/b_conv.hex",  // C_OUT int32
    parameter     W_FC_FILE   = "vectors/w_fc.hex",    // N_CLASSES*N_FEAT int8, [j][c][py][px]
    parameter     B_FC_FILE   = "vectors/b_fc.hex"     // N_CLASSES int32
) (
    input  logic        clk,
    input  logic        rst,
    // image write port
    input  logic        img_we,
    input  logic [$clog2(IMG*IMG)-1:0] img_addr,
    input  logic [7:0]  img_data,
    // control
    input  logic        start,
    output logic        busy,
    output logic        done,
    output logic [7:0]  class_out
);
    localparam int CONV_OUT = IMG - K + 1;
    localparam int P        = CONV_OUT / 2;        // pooled map size
    localparam int N_FEAT   = C_OUT * P * P;

    // ---------------- memories ----------------
    logic [7:0]         img_ram [IMG*IMG];
    logic signed [7:0]  feat_ram[N_FEAT];
    logic signed [7:0]  w_conv  [C_OUT*K*K];
    logic signed [31:0] b_conv  [C_OUT];
    logic signed [7:0]  w_fc    [N_CLASSES*N_FEAT];
    logic signed [31:0] b_fc    [N_CLASSES];

    initial begin
        $readmemh(W_CONV_FILE, w_conv);
        $readmemh(B_CONV_FILE, b_conv);
        $readmemh(W_FC_FILE, w_fc);
        $readmemh(B_FC_FILE, b_fc);
    end

    always_ff @(posedge clk) if (img_we) img_ram[img_addr] <= img_data;

    // ---------------- state ----------------
    typedef enum logic [2:0] {IDLE, CONV_MAC, CONV_ACT, FC_MAC, FC_STORE, FINISH, DRAIN} state_t;
    state_t state, after_drain;      // after_drain: where DRAIN goes next
    logic [1:0] drain_cnt;

    // Loop indices, only as wide as they need to be (32-bit ints made slow address logic).
    logic [$clog2(C_OUT+1)-1:0]     c;
    logic [$clog2(P+1)-1:0]         py, px;
    logic                           wy, wx;
    logic [$clog2(K+1)-1:0]         ky, kx;
    logic [$clog2(N_CLASSES+1)-1:0] j;
    logic [$clog2(N_FEAT+1)-1:0]    i;
    logic [$clog2(N_FEAT+1)-1:0]    feat_waddr;   // counts pooled outputs: (c*P + py)*P + px
    logic [$clog2(N_CLASSES*N_FEAT+1)-1:0] wfc_cnt; // counts FC weights: j*N_FEAT + i
    logic signed [31:0] acc;
    logic signed [7:0]  pool_max;
    logic signed [31:0] logits[N_CLASSES];
    int best;                        // argmax of logits (lowest index wins ties)

    always_comb begin
        best = 0;
        for (int n = 1; n < N_CLASSES; n++)
            if (logits[n] > logits[best]) best = n;
    end

    // ---------------- MAC pipeline ----------------
    logic [$clog2(IMG+1)-1:0]        row, col;
    logic [$clog2(IMG*IMG)-1:0]      img_raddr;
    logic [$clog2(C_OUT*K*K)-1:0]    wconv_raddr;
    logic [$clog2(N_FEAT)-1:0]       feat_raddr;
    logic [$clog2(N_CLASSES*N_FEAT)-1:0] wfc_raddr;
    logic [7:0]         pix;
    logic signed [7:0]  feat_q, wconv_q, wfc_q, mul_a, mul_b;
    logic signed [15:0] prod;
    logic v1, v2, v3;                // valid bit travelling with each MAC
    logic fc1, fc2;                  // 1 = FC operands, 0 = conv operands

    assign row = 2*py + wy + ky;
    assign col = 2*px + wx + kx;
    // pixel - 128 (uint8 -> int8) is done by flipping the MSB
    assign mul_a = fc2 ? feat_q : {~pix[7], pix[6:0]};
    assign mul_b = fc2 ? wfc_q  : wconv_q;

    always_ff @(posedge clk) begin
        // [1] read addresses
        img_raddr   <= row * IMG + col;
        wconv_raddr <= (c*K + ky)*K + kx;
        feat_raddr  <= i;
        wfc_raddr   <= wfc_cnt;
        fc1         <= (state == FC_MAC);
        // [2] memory data (registered read -> block RAM)
        pix     <= img_ram[img_raddr];
        wconv_q <= w_conv[wconv_raddr];
        feat_q  <= feat_ram[feat_raddr];
        wfc_q   <= w_fc[wfc_raddr];
        fc2     <= fc1;
        // [3] product: the only multiplier for data
        prod <= mul_a * mul_b;
        // valid bits
        if (rst) {v1, v2, v3} <= 3'b000;
        else begin
            v1 <= (state == CONV_MAC) || (state == FC_MAC);
            v2 <= v1;
            v3 <= v2;
        end
    end

    // ReLU + requantization of the finished conv sum: clip(round(acc / 2^SHIFT), 0, 127)
    logic signed [31:0] rounded;
    logic signed [7:0]  act, new_max;
    always_comb begin
        rounded = (acc + (32'sd1 <<< (SHIFT - 1))) >>> SHIFT;
        if (rounded < 0)        act = 8'sd0;
        else if (rounded > 127) act = 8'sd127;
        else                    act = rounded[7:0];
        new_max = (act > pool_max) ? act : pool_max;
    end

    // Pooled-feature write port (all four window positions done)
    always_ff @(posedge clk)
        if (state == CONV_ACT && wx && wy) feat_ram[feat_waddr] <= new_max;

    assign busy = (state != IDLE);

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            done  <= 1'b0;
        end else begin
            done <= 1'b0;
            if (v3) acc <= acc + prod;           // [4] accumulate
            case (state)
                IDLE: if (start) begin
                    c <= 0; py <= 0; px <= 0; wy <= 0; wx <= 0; ky <= 0; kx <= 0;
                    feat_waddr <= 0; wfc_cnt <= 0;
                    acc      <= b_conv[0];
                    pool_max <= 8'sd0;          // ReLU outputs are >= 0
                    state    <= CONV_MAC;
                end

                // K*K multiply-accumulates for one conv output
                CONV_MAC: begin
                    if (kx == K - 1) begin
                        kx <= 0;
                        if (ky == K - 1) begin
                            ky <= 0; drain_cnt <= 0; after_drain <= CONV_ACT; state <= DRAIN;
                        end
                        else ky <= ky + 1;
                    end else kx <= kx + 1;
                end

                // Activate, fold into the 2x2 max, move to the next window / pooled output
                CONV_ACT: begin
                    if (wx == 0) begin
                        wx <= 1; acc <= b_conv[c]; pool_max <= new_max; state <= CONV_MAC;
                    end else if (wy == 0) begin
                        wx <= 0; wy <= 1; acc <= b_conv[c]; pool_max <= new_max; state <= CONV_MAC;
                    end else begin
                        // all four window positions done: store the pooled feature
                        feat_waddr <= feat_waddr + 1'b1;
                        wx <= 0; wy <= 0; pool_max <= 8'sd0;
                        if (px < P - 1) begin
                            px <= px + 1; acc <= b_conv[c]; state <= CONV_MAC;
                        end else if (py < P - 1) begin
                            px <= 0; py <= py + 1; acc <= b_conv[c]; state <= CONV_MAC;
                        end else if (c < C_OUT - 1) begin
                            px <= 0; py <= 0; c <= c + 1; acc <= b_conv[c + 1]; state <= CONV_MAC;
                        end else begin
                            j <= 0; i <= 0; acc <= b_fc[0]; state <= FC_MAC;
                        end
                    end
                end

                // Fully connected: N_FEAT multiply-accumulates per class
                FC_MAC: begin
                    wfc_cnt <= wfc_cnt + 1'b1;
                    if (i == N_FEAT - 1) begin
                        drain_cnt <= 0; after_drain <= FC_STORE; state <= DRAIN;
                    end else i <= i + 1;
                end

                // Let the last three products reach the accumulator
                DRAIN: begin
                    drain_cnt <= drain_cnt + 1'b1;
                    if (drain_cnt == 2) state <= after_drain;
                end

                FC_STORE: begin
                    logits[j] <= acc;
                    if (j == N_CLASSES - 1) state <= FINISH;
                    else begin j <= j + 1; i <= 0; acc <= b_fc[j + 1]; state <= FC_MAC; end
                end

                // Argmax (computed combinationally above)
                FINISH: begin
                    class_out <= best[7:0];
                    done  <= 1'b1;
                    state <= IDLE;
                end

                default: state <= IDLE;
            endcase
        end
    end
endmodule
