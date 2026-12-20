# Run any testbench: make test TB=tb_requant_relu
# The file must be tb/<TB>.sv and its top module must be named <TB>.
TB ?= tb_requant_relu
VIVADO_BIN ?= C:/2026.1/Vivado/bin
PYTHON ?= python

.PHONY: test requant roms

test:
	powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./run_tb.ps1 -Testbench "$(TB)" -VivadoBin "$(VIVADO_BIN)"

# Keep the original shortcut working.
requant:
	powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./run_tb.ps1 -Testbench tb_requant_relu -VivadoBin "$(VIVADO_BIN)"

# Regenerate ROM files after changing the exported model data.
roms:
	"$(PYTHON)" sw/generate_rom_files.py
