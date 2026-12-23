`timescale 1ns/1ps

// Unit testbench for fc_layer. Tests 1-7 use the FC1 size (196 -> 64, 16 lanes)
// and test 8 uses the FC2 size (64 -> 10, 16 lanes).
//
// The big structural difference from tb_mac_lane: fc_layer does NOT own its
// activation memory. It PULLS one activation per cycle by driving act_addr and
// expecting act_data back one cycle later. This testbench therefore has to play
// the part digit_top's image ROM plays -- see the activation memory model below.

module tb_fc_layer;

    localparam int N_IN  = 196;
    localparam int N_OUT = 64;
    localparam int LANES = 16;

    // Mirrors fc_layer's own localparam.
    localparam int NUM_BATCHES = (N_OUT + LANES - 1) / LANES;   // 4 for FC1
    localparam int MEM_DEPTH   = NUM_BATCHES * N_IN;            // 784 per lane

    logic clk;
    logic rst;
    logic start;
    logic [$clog2(N_IN)-1:0] act_addr;
    logic [8:0]              act_data;
    logic busy;
    logic done;
    logic signed [31:0] acc_out [0:N_OUT-1];

    // ---------------- testbench-side copies (one source of truth) ------------
    logic signed [7:0]  exp_weight [0:LANES-1][0:MEM_DEPTH-1];
    logic signed [31:0] exp_bias   [0:LANES-1][0:NUM_BATCHES-1];
    // act_mem is an int on purpose. If it were an unsigned logic [7:0], then
    // signed weight * unsigned activation would be calculated as UNSIGNED, and a
    // weight of -50 would be treated as 206 in the reference model.
    int                 act_mem    [0:N_IN-1];     // the "image" this layer reads (0..255)
    logic signed [31:0] exp_acc    [0:N_OUT-1];    // reference model output

    // NOTE: fc_layer builds each filename as "<FILE_PREFIX>_lane<i>_weights.hex",
    // so an empty prefix still yields "_lane0_weights.hex" -- a NON-empty string.
    // rom.sv therefore attempts $readmemh and prints ~32 "cannot be opened"
    // warnings. They are harmless (the ROMs are written through the back door
    // below), but unlike mac_lane there is no way to switch the file load off.
    fc_layer #(
        .N_IN(N_IN),
        .N_OUT(N_OUT),
        .LANES(LANES),
        .FILE_PREFIX("")
    ) dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .act_addr(act_addr),
        .act_data(act_data),
        .busy(busy),
        .done(done),
        .acc_out(acc_out)
    );

    // ------------------- second DUT, FC2 size (test 8) ------------------------
    // Parameters are fixed when the design is built, so the FC2 size needs its
    // own instance, with its own signals and its own expected values.
    localparam int FC2_N_IN  = 64;
    localparam int FC2_N_OUT = 10;

    logic fc2_start;
    logic [$clog2(FC2_N_IN)-1:0] fc2_act_addr;
    logic [8:0]                  fc2_act_data;
    logic fc2_busy;
    logic fc2_done;
    logic signed [31:0] fc2_acc_out [0:FC2_N_OUT-1];

    logic signed [7:0]  fc2_weight  [0:LANES-1][0:FC2_N_IN-1];
    logic signed [31:0] fc2_bias    [0:LANES-1];
    int                 fc2_act_mem [0:FC2_N_IN-1];
    logic signed [31:0] fc2_exp_acc [0:FC2_N_OUT-1];

    fc_layer #(
        .N_IN(FC2_N_IN),
        .N_OUT(FC2_N_OUT),
        .LANES(LANES),
        .FILE_PREFIX("")
    ) dut_fc2 (
        .clk(clk),
        .rst(rst),
        .start(fc2_start),
        .act_addr(fc2_act_addr),
        .act_data(fc2_act_data),
        .busy(fc2_busy),
        .done(fc2_done),
        .acc_out(fc2_acc_out)
    );

    // ------------------------- per-lane ROM loader ---------------------------
    // A procedural for-loop CANNOT index mac_lane_gen[] with a variable -- xsim
    // rejects it ("'mac_lane_inst' is not declared under prefix 'mac_lane_gen'").
    // A genvar loop works because it creates one static reference per lane.
    //
    // Each lane fills its own slice of exp_weight/exp_bias and copies it in, so
    // the testbench's expected values and the DUT's ROMs come from one place.
    genvar gl;
    generate
        for (gl = 0; gl < LANES; gl++) begin : rom_loader
            initial begin
                for (int a = 0; a < MEM_DEPTH; a++) begin
                    exp_weight[gl][a] = ((gl*7 + a*3) % 101) - 50;   // inside int8
                    dut.mac_lane_gen[gl].mac_lane_inst.weight_rom.memory[a] = exp_weight[gl][a];
                end
                for (int b = 0; b < NUM_BATCHES; b++) begin
                    exp_bias[gl][b] = (gl*100) - (b*37);
                    dut.mac_lane_gen[gl].mac_lane_inst.bias_rom.memory[b] = exp_bias[gl][b];
                end
            end
        end
    endgenerate

    // Same loader for the FC2 instance. It has one batch, so one bias per lane.
    // Lanes 10-15 get weights too, even though FC2 never uses their results.
    generate
        for (gl = 0; gl < LANES; gl++) begin : fc2_rom_loader
            initial begin
                for (int a = 0; a < FC2_N_IN; a++) begin
                    fc2_weight[gl][a] = ((gl*13 + a*5) % 101) - 50;
                    dut_fc2.mac_lane_gen[gl].mac_lane_inst.weight_rom.memory[a] = fc2_weight[gl][a];
                end
                fc2_bias[gl] = 500 - (gl*90);
                dut_fc2.mac_lane_gen[gl].mac_lane_inst.bias_rom.memory[0] = fc2_bias[gl];
            end
        end
    endgenerate

    // 100 MHz clock: 5 ns low, then 5 ns high.
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // ------------------------- activation memory model -----------------------
    // This MUST be a registered (1-cycle) read, exactly like digit_top's image
    // ROM. fc_layer's FILL0/FILL1 states and mac_lane's internal buffer FF are
    // both sized assuming this latency. Respond combinationally and every
    // weight/activation pair lines up wrong.
    always_ff @(posedge clk) begin
        if (rst) act_data <= 9'b0;
        else     act_data <= act_mem[act_addr];   // 0..255 always fits in 9 bits
    end

    // Same thing for the FC2 instance.
    always_ff @(posedge clk) begin
        if (rst) fc2_act_data <= 9'b0;
        else     fc2_act_data <= fc2_act_mem[fc2_act_addr];
    end

    // ------------------------------ harness ---------------------------------
    int errors     = 0;
    int checks_run = 0;

    task automatic check (
        input string test_name,
        input logic signed [31:0] expected,
        input logic signed [31:0] actual
    );
        checks_run++;
        if (actual !== expected) begin
            $error("Test failed: %s, expected=%0d, actual=%0d", test_name, expected, actual);
            errors++;
        end
    endtask

    // Test 7 monitor: runs by itself during EVERY test and counts bad addresses.
    // The result is checked once, near the end of the stimulus block.
    int addr_errors = 0;
    always @(negedge clk) begin
        if (busy && act_addr > N_IN-1) addr_errors++;
    end

    // watchdog -- FC1 is ~801 cycles (8 us), so this allows many runs
    localparam int TIMEOUT_NS = 500_000;
    initial begin
        #TIMEOUT_NS;
        $fatal(1, "Testbench timed out after %0d ns", TIMEOUT_NS);
    end

    // ---------------------------- helper tasks -------------------------------

    // Hold start high for exactly one clock cycle.
    task automatic pulse_start ();
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
    endtask

    // Wait for done and count how many cycles it took. The limit means a stuck
    // DUT stops the test here instead of running forever.
    task automatic wait_done (output int cycles);
        cycles = 0;
        while (!done) begin
            @(negedge clk);
            cycles++;
            if (cycles > 5000) $fatal(1, "wait_done: done never went high");
        end
    endtask

    // One complete run: start it, then wait for it to finish.
    task automatic run_layer (output int cycles);
        pulse_start();
        wait_done(cycles);
    endtask

    // Load a new image and work out its 64 expected answers. Tests use different
    // images so that old results left in acc_out cannot pass by accident.
    task automatic load_image (input int step, input int offset);
        for (int i = 0; i < N_IN; i++) begin
            act_mem[i] = (i*step + offset) % 256;
        end
        compute_reference();
    endtask

    // Reference model: what every one of the N_OUT neurons should contain.
    // Lane mapping is STRIDED -- neuron n lives in lane (n % LANES) and is
    // computed during batch (n / LANES); that lane's weights for batch b start
    // at address b*N_IN. (See docs/lab3_rtl_datapath.md.)
    task automatic compute_reference ();
        int lane, batch;
        for (int n = 0; n < N_OUT; n++) begin
            lane  = n % LANES;
            batch = n / LANES;
            exp_acc[n] = exp_bias[lane][batch];
            for (int i = 0; i < N_IN; i++)
                exp_acc[n] = exp_acc[n] + exp_weight[lane][batch*N_IN + i] * act_mem[i];
        end
    endtask

    // Compare all N_OUT outputs against the reference model.
    task automatic check_outputs (input string run_name);
        for (int n = 0; n < N_OUT; n++) begin
            check($sformatf("%s_acc_out_%0d", run_name, n), exp_acc[n], acc_out[n]);
        end
    endtask

    // ------------------------------ stimulus ---------------------------------
    initial begin
        int cycles;
        int normal_cycles;
        int busy_low_count;

        rst       = 1'b1;
        start     = 1'b0;
        fc2_start = 1'b0;

        // Reset is synchronous, so hold it across two rising edges.
        repeat (2) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // Safe to work out the expected answers here: time has advanced, so every time-0
        // initial block (including all 16 rom_loader blocks) has finished.
        load_image(11, 5);

        // GOTCHA if you ever read a ROM back directly: rom.sv declares
        // "logic [DATA_W-1:0] memory", i.e. UNSIGNED. Reading memory[a] into a
        // signed comparison zero-extends it, so a stored -50 reads back as 206.
        // Wrap it in $signed(...) when comparing.

        // ---- Test 1: reset ----
        // Nothing has been started yet, so every output should be 0.
        check("reset_busy", 0, busy);
        check("reset_done", 0, done);
        for (int n = 0; n < N_OUT; n++) begin
            check($sformatf("reset_acc_out_%0d", n), 0, acc_out[n]);
        end
        $display("Test 1 (reset) finished, errors so far = %0d", errors);

        // ---- Test 2: one full run, compare every output ----
        // Check all 64 outputs, not just a few. If a result lands in the wrong
        // slot, some outputs can still be correct by luck.
        run_layer(cycles);
        check_outputs("first_run");
        $display("Test 2 (first run) finished, errors so far = %0d", errors);

        // ---- Test 3: busy and done ----
        // busy must stay high for the whole run, and done must be high for
        // exactly one cycle.
        pulse_start();
        busy_low_count = 0;
        cycles = 0;
        while (!done) begin
            if (busy !== 1'b1) busy_low_count++;
            @(negedge clk);
            cycles++;
            if (cycles > 5000) $fatal(1, "test 3: done never went high");
        end
        check("busy_high_whole_run", 0, busy_low_count);
        check("busy_low_when_done", 0, busy);

        @(negedge clk);                  // one cycle later, done must be low again
        check("done_lasts_one_cycle", 0, done);
        check("busy_low_after_done", 0, busy);
        $display("Test 3 (busy and done) finished, errors so far = %0d", errors);

        // ---- Test 4: second image, no reset in between ----
        // If the batch counter is not cleared, this run only computes the last
        // batch and the other 48 outputs still belong to the old image.
        load_image(29, 17);
        run_layer(normal_cycles);        // remember the length for test 5
        check_outputs("second_image");
        $display("Test 4 (second image) finished, errors so far = %0d", errors);

        // ---- Test 5: start pulsed in the middle of a run ----
        // fc_layer must ignore it. Checking the outputs is not enough: if the FSM
        // restarted the batch, the answers would still be right, just late. So
        // also check that the run took as long as the normal one in test 4.
        load_image(7, 100);
        pulse_start();
        repeat (300) @(negedge clk);     // now inside batch 1
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        wait_done(cycles);
        cycles = cycles + 301;           // add the cycles before wait_done
        check_outputs("start_mid_run");
        check("start_mid_run_cycles", normal_cycles, cycles);
        $display("Test 5 (start mid-run) finished, errors so far = %0d", errors);

        // ---- Test 6: reset in the middle of a run ----
        load_image(19, 60);
        pulse_start();
        repeat (300) @(negedge clk);     // batch 0 is already stored in acc_out
        check("busy_before_mid_reset", 1, busy);
        rst = 1'b1;
        @(negedge clk);
        rst = 1'b0;
        check("mid_reset_busy", 0, busy);
        check("mid_reset_done", 0, done);
        for (int n = 0; n < N_OUT; n++) begin
            check($sformatf("mid_reset_acc_out_%0d", n), 0, acc_out[n]);
        end

        // The next run must work normally.
        run_layer(cycles);
        check_outputs("after_mid_reset");
        $display("Test 6 (reset mid-run) finished, errors so far = %0d", errors);

        // ---- Test 7: act_addr stays in range ----
        // The monitor near the top has been watching every run so far.
        check("act_addr_in_range", 0, addr_errors);
        $display("Test 7 (act_addr range) finished, errors so far = %0d", errors);

        // ---- Test 8: FC2 size, 64 inputs and 10 outputs ----
        // There is only one batch, so output n simply comes from lane n.
        for (int i = 0; i < FC2_N_IN; i++) begin
            fc2_act_mem[i] = (i*23 + 9) % 128;    // FC1 outputs are 0..127
        end
        for (int n = 0; n < FC2_N_OUT; n++) begin
            fc2_exp_acc[n] = fc2_bias[n];
            for (int i = 0; i < FC2_N_IN; i++) begin
                fc2_exp_acc[n] = fc2_exp_acc[n] + fc2_weight[n][i] * fc2_act_mem[i];
            end
        end

        @(negedge clk);
        fc2_start = 1'b1;
        @(negedge clk);
        fc2_start = 1'b0;
        cycles = 0;
        while (!fc2_done) begin
            @(negedge clk);
            cycles++;
            if (cycles > 5000) $fatal(1, "test 8: fc2_done never went high");
        end
        for (int n = 0; n < FC2_N_OUT; n++) begin
            check($sformatf("fc2_acc_out_%0d", n), fc2_exp_acc[n], fc2_acc_out[n]);
        end
        $display("Test 8 (FC2 size) finished, errors so far = %0d", errors);

        // ------------------------------ summary ------------------------------
        $display("");
        $display("---------------------------------------------");
        if (errors == 0)
            $display("PASS: tb_fc_layer -- %0d checks, 0 failures", checks_run);
        else
            $display("FAIL: tb_fc_layer -- %0d checks, %0d failures", checks_run, errors);
        $display("---------------------------------------------");

        if (errors != 0) $fatal(2, "tb_fc_layer: %0d error(s)", errors);
        $finish;
    end

endmodule
