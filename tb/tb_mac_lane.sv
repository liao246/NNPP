`timescale 1ns/1ps

module tb_mac_lane;

    // Small memories make the first tests easier to follow.
    localparam int LOCAL_MEM_DEPTH = 4;
    localparam int BIAS_DEPTH = 2;

    logic clk;
    logic rst;
    logic [$clog2(LOCAL_MEM_DEPTH)-1:0] weight_addr;
    logic [8:0] act_data;
    logic acc_clear;
    logic [$clog2(BIAS_DEPTH)-1:0] bias_addr;
    logic acc_en;
    logic signed [31:0] acc_out;

    mac_lane #(
        .LOCAL_MEM_DEPTH(LOCAL_MEM_DEPTH),
        .BIAS_DEPTH(BIAS_DEPTH),
        .WEIGHT_INIT_FILE(""),
        .BIAS_INIT_FILE("")
    ) dut (
        .clk(clk),
        .rst(rst),
        .weight_addr(weight_addr),
        .act_data(act_data),
        .acc_clear(acc_clear),
        .bias_addr(bias_addr),
        .acc_en(acc_en),
        .acc_out(acc_out)
    );

    // 100 MHz clock: 5 ns low, then 5 ns high.
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst = 1'b1;
        weight_addr = '0;
        act_data = '0;
        acc_clear = 1'b0;
        bias_addr = '0;
        acc_en = 1'b0;

        // Testbench-only setup: fill the ROMs directly instead of loading files.
        // TODO: Replace these zeros with known weights and biases for your tests.
        for (int i = 0; i < LOCAL_MEM_DEPTH; i++) begin
            dut.weight_rom.memory[i] = i;
        end
        for (int i = 0; i < BIAS_DEPTH; i++) begin
            dut.bias_rom.memory[i] = i;
        end

        // Reset is synchronous, so keep it high across two rising edges.
        repeat (2) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // TODO: Add self-checking test cases here.
        // Start with reset, bias loading (acc_clear), and holding (acc_en = 0).
        // Then test multiplication and accumulation with known operands.
        //
        // Change inputs on falling edges to avoid racing the DUT's registers.
        // Check outputs after a rising edge followed by #1.
        //
        // Account for the pipeline before enabling accumulation:
        // weight_addr -> address register -> registered weight ROM output
        // act_data -> activation register
        // The accumulator uses the values already stored before its clock edge.

        $display("mac_lane skeleton finished; functional checks still need to be added.");
        $finish;
    end

endmodule
