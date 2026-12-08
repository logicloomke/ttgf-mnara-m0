# Makefile
# See https://docs.cocotb.org/en/stable/quickstart.html for more info

# defaults
SIM ?= icarus
FST ?= -fst # Use more efficient FST format
TOPLEVEL_LANG ?= verilog
SRC_DIR = $(PWD)/../src
PROJECT_SOURCES = tt_um_mnara_engine.v

ifneq ($(GATES),yes)

# RTL simulation:
SIM_BUILD				= sim_build/rtl
COMPILE_ARGS    += -DMNARA_SIM
VERILOG_SOURCES += $(addprefix $(SRC_DIR)/,$(PROJECT_SOURCES))

else

# Gate level simulation:
SIM_BUILD				= sim_build/gl
COMPILE_ARGS    += -DGL_TEST
COMPILE_ARGS    += -DFUNCTIONAL
COMPILE_ARGS    += -DUSE_POWER_PINS
COMPILE_ARGS    += -DSIM
COMPILE_ARGS    += -DUNIT_DELAY=\#1
VERILOG_SOURCES += $(PDK_ROOT)/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0/verilog/primitives.v
VERILOG_SOURCES += $(PDK_ROOT)/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0/verilog/gf180mcu_fd_sc_mcu7t5v0.v

# The built netlist is copied in as gate_level_netlist.v by the GDS action
# workflow. Its register and clock-gate cells are swapped for the stand-ins in
# gl_cells.v, which change their outputs one time unit after the clock edge
# (the library's own models do it in zero time, which is not safe with gated
# clocks: see gl_cells.v). Every other cell is the library's own model.
VERILOG_SOURCES += $(PWD)/gl_cells.v
VERILOG_SOURCES += $(PWD)/gate_level_unit.v

endif

# Allow sharing configuration between design and testbench via `include`:
COMPILE_ARGS 		+= -I$(SRC_DIR)

# Include the testbench sources:
VERILOG_SOURCES += $(PWD)/tb.v
TOPLEVEL = tb

# List test modules to run, separated by commas and without the .py suffix:
COCOTB_TEST_MODULES = test

# include cocotb's make rules to take care of the simulator setup
include $(shell cocotb-config --makefiles)/Makefile.sim

# (kept below the include so that it never becomes the default target)
$(PWD)/gate_level_unit.v: $(PWD)/gate_level_netlist.v
	sed -E 's/gf180mcu_fd_sc_mcu7t5v0__(dffn?q|icgtp)_[0-9]+ /mnara_gl_\1 /' $< > $@
