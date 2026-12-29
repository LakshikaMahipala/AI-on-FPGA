# make test  -> reference-model unit tests (pytest)
# make sim   -> generate vectors, simulate core + full UART system (Icarus Verilog >= 11)
# WEIGHTS=model/exported_weights.npz make sim   -> verify with trained weights
# make pnr   -> synthesize, place, route and time on a Lattice ECP5-25F (OSS CAD Suite)
# make synth-xilinx -> resource estimate for Xilinx 7-series / Zynq-7000 (synthesis only)
PYTHON ?= python3
IVERILOG = iverilog -g2012 -I vectors
WEIGHTS ?=
YOSYS ?= yosys
NEXTPNR ?= nextpnr-ecp5
FREQ ?= 50
RTL = rtl/uart_rx.sv rtl/uart_tx.sv rtl/cnn_core.sv rtl/stress_top.sv
.PHONY: all test vectors sim synth pnr synth-xilinx clean
all: test sim

test:
	cd reference && $(PYTHON) -m pytest -q

vectors:
	cd reference && $(PYTHON) gen_vectors.py --out ../vectors $(if $(WEIGHTS),--weights ../$(WEIGHTS))

sim: vectors
	@mkdir -p build
	$(IVERILOG) -o build/tb_cnn_core.vvp rtl/cnn_core.sv tb/tb_cnn_core.sv
	vvp -n build/tb_cnn_core.vvp | tee build/tb_cnn_core.log
	@grep -q "^PASS" build/tb_cnn_core.log
	$(IVERILOG) -o build/tb_stress_top.vvp rtl/uart_rx.sv rtl/uart_tx.sv rtl/cnn_core.sv rtl/stress_top.sv tb/tb_stress_top.sv
	vvp -n build/tb_stress_top.vvp | tee build/tb_stress_top.log
	@grep -q "^PASS" build/tb_stress_top.log
	@echo "All stress-detector testbenches passed."

synth: vectors
	@mkdir -p build
	$(YOSYS) -q -l build/synth.log -p "read_verilog -sv $(RTL); synth_ecp5 -top stress_top -json build/stress_top.json; tee -o build/synth_stat.txt stat"

# No board pins are assigned: this checks fit and speed, it is not a bitstream for a real board.
pnr: synth
	$(NEXTPNR) --25k --package CABGA381 --speed 6 --freq $(FREQ) --json build/stress_top.json --lpf-allow-unconstrained --textcfg build/stress_top.config --report build/timing.json > build/pnr.log 2>&1 || (tail -5 build/pnr.log; exit 1)
	@grep -E "TRELLIS_COMB:|TRELLIS_FF:|DP16KD:|MULT18X18D:" build/pnr.log | head -4
	@grep "Max frequency" build/pnr.log | tail -1

synth-xilinx: vectors
	@mkdir -p build
	$(YOSYS) -q -l build/xilinx.log -p "read_verilog -sv $(RTL); synth_xilinx -family xc7 -top stress_top; tee -o build/xilinx_stat.txt stat -tech xilinx"
	@cat build/xilinx_stat.txt

clean:
	rm -rf build vectors
