`timescale 1ns/1ps

module tb_mac_lane;

    localparam int LOCAL_MEM_DEPTH = 784;
    localparam int BIAS_DEPTH = 4;

    logic clk;
    logic rst;
    logic [$clog2(LOCAL_MEM_DEPTH)-1:0] weight_addr;
    logic [8:0] act_data;
    logic acc_clear;
    logic [$clog2(BIAS_DEPTH)-1:0] bias_addr;
    logic acc_en;
    logic signed [31:0] acc_out;
    logic signed [31:0] exp_bias [0:BIAS_DEPTH-1];
    logic signed [7:0] expected_weights [0:LOCAL_MEM_DEPTH-1];

    // Used by the 196-term streams (tests 10 and 11).
    int act_vec [0:195];
    int expected_sum;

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

    int errors = 0;
    task automatic check (
        input string test_name,
        input logic signed [31:0] expected,
        input logic signed [31:0] actual
    );
        if (actual !== expected) begin
            $error("Test failed: %s, expected=%0d, actual=%0d", test_name, expected, actual);
            errors++;
        end else begin
            $display("Test passed: %s, output=%0d", test_name, actual);
        end

    endtask

    task automatic load_bias (
        input logic [$clog2(BIAS_DEPTH)-1:0] addr
    );
        bias_addr = addr;
        @(negedge clk);
        acc_clear = 1'b1;
        @(negedge clk);
        acc_clear = 1'b0;
    endtask

    // watchdog
    localparam int TIMEOUT_NS = 100_000;
    initial begin
        #TIMEOUT_NS;
        $fatal(1, "Testbench timed out after %0d ns", TIMEOUT_NS);
    end

    

    initial begin
        rst = 1'b1;
        weight_addr = '0;
        act_data = '0;
        acc_clear = 1'b0;
        bias_addr = '0;
        acc_en = 1'b0;

        // Testbench-only setup: fill the ROMs directly instead of loading files.
        for (int i = 0; i < LOCAL_MEM_DEPTH; i++) begin
            expected_weights[i] = (i % 101) - 50;  // Example weights: -50 to +50
        end
        for (int i = 0; i < LOCAL_MEM_DEPTH; i++) begin
            dut.weight_rom.memory[i] = expected_weights[i];
        end

        // The (i % 101) - 50 pattern never produces the signed int8 extremes,
        // so write them into two spare addresses for test 6.
        expected_weights[700] = 127;    // largest positive weight
        expected_weights[701] = -128;   // largest negative weight
        dut.weight_rom.memory[700] = expected_weights[700];
        dut.weight_rom.memory[701] = expected_weights[701];

        // Test 11 streams 196 terms of the most negative weight.
        for (int i = 200; i < 396; i++) begin
            expected_weights[i] = -128;
            dut.weight_rom.memory[i] = expected_weights[i];
        end

        // One source of truth for the bias values: initialise the testbench's
        // own copy first, then push it into the DUT's ROM.
        exp_bias = '{100, -200, 300, -400};
        for (int i = 0; i < BIAS_DEPTH; i++) begin
            dut.bias_rom.memory[i] = exp_bias[i];
        end



        // Reset is synchronous, so keep it high across two rising edges.
        repeat (2) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        check("reset", 0, acc_out);

        // bias load test
        for (int i = 0; i < BIAS_DEPTH; i++) begin
            load_bias(i);
            check($sformatf("load_bias_%0d", i), exp_bias[i], acc_out);
        end

        // bias hold test
        @(negedge clk);
        load_bias(0);
        @(negedge clk);
        check("bias_hold", exp_bias[0], acc_out);
        @(negedge clk);
        check("bias_hold_next", exp_bias[0], acc_out);
        @(negedge clk);
        check("bias_hold_next_next", exp_bias[0], acc_out);

        // Test 4: single multiply-accumulate -- to be written

        load_bias(0);
        @(negedge clk);
        weight_addr = 3;
        @(negedge clk);
        act_data = 5;
        @(negedge clk);
        acc_en = 1'b1;

        @(negedge clk);
        acc_en = 1'b0;
        check("single_mac", exp_bias[0] + expected_weights[3]*5, acc_out);


        // Test 5: streaming 4 terms -- checks that weight[n] pairs with act[n].
        // Both sequences vary, so any off-by-one in the pairing changes the sum.
        // 128 and 255 also probe the activation's zero-extension (bit 7 set).
        //
        //   weights: expected_weights[0..3] = -50, -49, -48, -47
        //   acts:                               1, 128, 255,   7
        //   expected = bias[1] + sum(w[n] * a[n])

        @(negedge clk);
        load_bias(1);
        weight_addr = 0;                 // k=0
        @(negedge clk);
        weight_addr = 1;                 // k=1
        act_data    = 9'd1;              //   activation for term 0
        @(negedge clk);
        weight_addr = 2;                 // k=2
        act_data    = 9'd128;            //   activation for term 1
        acc_en      = 1'b1;              //   term 0 accumulates at this posedge
        @(negedge clk);
        weight_addr = 3;                 // k=3
        act_data    = 9'd255;            //   activation for term 2
        @(negedge clk);
        act_data    = 9'd7;              // k=4: last address already sent
        @(negedge clk);
                                         // k=5: drain
        @(negedge clk);
        acc_en = 1'b0;
        check("stream_align",
              exp_bias[1]
                + expected_weights[0]*1
                + expected_weights[1]*128
                + expected_weights[2]*255
                + expected_weights[3]*7,
              acc_out);


        // ---- Test 6: operand extremes ----
        // 6a: largest positive weight (+127) times the largest activation (255).
        //     expected = 100 + (127 * 255) = 32485
        load_bias(0);
        @(negedge clk);
        weight_addr = 700;
        @(negedge clk);
        act_data = 255;
        @(negedge clk);
        acc_en = 1'b1;
        @(negedge clk);
        acc_en = 1'b0;
        check("extreme_weight_pos", exp_bias[0] + expected_weights[700]*255, acc_out);

        // 6b: most negative weight (-128) times 255. This is the one that proves
        //     the weight is read as SIGNED -- if it were unsigned the product
        //     would come out at +128*255 instead of -128*255.
        //     expected = 100 + (-128 * 255) = -32540
        load_bias(0);
        @(negedge clk);
        weight_addr = 701;
        @(negedge clk);
        act_data = 255;
        @(negedge clk);
        acc_en = 1'b1;
        @(negedge clk);
        acc_en = 1'b0;
        check("extreme_weight_neg", exp_bias[0] + expected_weights[701]*255, acc_out);

        // 6c: an activation of zero must contribute nothing at all.
        load_bias(0);
        @(negedge clk);
        weight_addr = 700;
        @(negedge clk);
        act_data = 0;
        @(negedge clk);
        acc_en = 1'b1;
        @(negedge clk);
        acc_en = 1'b0;
        check("zero_activation", exp_bias[0], acc_out);

        // ---- Test 7: high weight addresses ----
        // Every test so far used addresses 0-3, which only exercises the bottom
        // 2 bits of a 10-bit address bus. Stream four terms from the top of the
        // memory instead, so a fault in the upper address bits shows up.
        //   expected_weights[780..783] = 23, 24, 25, 26
        load_bias(0);
        weight_addr = 780;               // k=0
        @(negedge clk);
        weight_addr = 781;               // k=1
        act_data    = 1;
        @(negedge clk);
        weight_addr = 782;               // k=2
        act_data    = 128;
        acc_en      = 1'b1;
        @(negedge clk);
        weight_addr = 783;               // k=3
        act_data    = 255;
        @(negedge clk);
        act_data    = 7;                 // k=4
        @(negedge clk);
                                         // k=5: drain
        @(negedge clk);
        acc_en = 1'b0;
        check("high_addresses",
              exp_bias[0]
                + expected_weights[780]*1
                + expected_weights[781]*128
                + expected_weights[782]*255
                + expected_weights[783]*7,
              acc_out);

        // ---- Test 8: acc_clear wins over acc_en ----
        // mac_lane checks acc_clear FIRST, so when both are high the accumulator
        // must load the bias and ignore the multiply. fc_layer never asserts both,
        // but pinning it here stops a future refactor from silently inverting it.
        load_bias(0);
        @(negedge clk);
        weight_addr = 0;
        @(negedge clk);
        act_data = 10;
        @(negedge clk);
        acc_en = 1'b1;                   // accumulator now moves away from the bias
        @(negedge clk);
        bias_addr  = 2;                  // both controls high at the next posedge
        acc_clear  = 1'b1;
        @(negedge clk);
        acc_clear  = 1'b0;
        acc_en     = 1'b0;
        check("clear_beats_en", exp_bias[2], acc_out);

        // ---- Test 9: two back-to-back batches ----
        // This is fc_layer's real pattern: four batches reusing the same lane.
        // Batch B must start from ITS bias, not carry batch A's total forward.

        // Batch A: addresses 0-3 with bias[0].
        load_bias(0);
        weight_addr = 0;
        @(negedge clk);
        weight_addr = 1;
        act_data    = 1;
        @(negedge clk);
        weight_addr = 2;
        act_data    = 128;
        acc_en      = 1'b1;
        @(negedge clk);
        weight_addr = 3;
        act_data    = 255;
        @(negedge clk);
        act_data    = 7;
        @(negedge clk);
        @(negedge clk);
        acc_en = 1'b0;
        check("batch_A",
              exp_bias[0]
                + expected_weights[0]*1
                + expected_weights[1]*128
                + expected_weights[2]*255
                + expected_weights[3]*7,
              acc_out);

        // Batch B: different addresses, different bias, different activations.
        load_bias(2);
        weight_addr = 10;
        @(negedge clk);
        weight_addr = 11;
        act_data    = 2;
        @(negedge clk);
        weight_addr = 12;
        act_data    = 3;
        acc_en      = 1'b1;
        @(negedge clk);
        weight_addr = 13;
        act_data    = 4;
        @(negedge clk);
        act_data    = 5;
        @(negedge clk);
        @(negedge clk);
        acc_en = 1'b0;
        check("batch_B",
              exp_bias[2]
                + expected_weights[10]*2
                + expected_weights[11]*3
                + expected_weights[12]*4
                + expected_weights[13]*5,
              acc_out);

        // ---- Test 10: full 196-term stream ----
        // Same length fc_layer actually runs. 196 stages cannot be unrolled, so
        // this is the same staircase written as a loop:
        //   weight_addr for term k, act_data for term k-1, acc_en once k >= 2.

        // Work out the answer first -- this does not touch the DUT at all.
        expected_sum = exp_bias[1];
        for (int i = 0; i < 196; i++) begin
            act_vec[i] = (i*7 + 3) % 256;
            expected_sum = expected_sum + expected_weights[i] * act_vec[i];
        end

        load_bias(1);
        for (int k = 0; k <= 197; k++) begin
            if (k < 196)             weight_addr = k;
            if (k >= 1 && k <= 196)  act_data    = act_vec[k-1];
            if (k >= 2)              acc_en      = 1'b1;
            @(negedge clk);
        end
        acc_en = 1'b0;
        check("full_196_stream", expected_sum, acc_out);

        // ---- Test 11: worst-case magnitude ----
        // 196 terms of the most negative weight times the largest activation:
        //   196 * (-128) * 255 = -6,397,440, which must not wrap a 32-bit signed
        //   accumulator. Every activation is identical here, so this test says
        //   nothing about alignment -- it is purely about headroom.
        load_bias(0);
        for (int k = 0; k <= 197; k++) begin
            if (k < 196)             weight_addr = 200 + k;
            if (k >= 1 && k <= 196)  act_data    = 255;
            if (k >= 2)              acc_en      = 1'b1;
            @(negedge clk);
        end
        acc_en = 1'b0;
        check("worst_case_magnitude", exp_bias[0] + 196*(-128)*255, acc_out);

        // ---- Test 12: reset from a dirty accumulator ----
        // Test 1 only proved reset works from an X state at time zero. This
        // proves reset RECOVERS -- it clears an accumulator holding real data.
        load_bias(0);
        @(negedge clk);
        weight_addr = 0;
        @(negedge clk);
        act_data = 100;
        @(negedge clk);
        acc_en = 1'b1;
        @(negedge clk);
        acc_en = 1'b0;
        check("dirty_before_reset", exp_bias[0] + expected_weights[0]*100, acc_out);

        rst = 1'b1;                      // synchronous reset: one posedge is enough
        @(negedge clk);
        rst = 1'b0;
        check("reset_from_dirty", 0, acc_out);


        $display("");
        $display("---------------------------------------------");
        if (errors == 0)
            $display("PASS: tb_mac_lane -- all checks passed");
        else
            $display("FAIL: tb_mac_lane -- %0d check(s) failed", errors);
        $display("---------------------------------------------");

        if (errors != 0) $fatal(2, "tb_mac_lane: %0d error(s)", errors);
        $finish;
    end

endmodule
