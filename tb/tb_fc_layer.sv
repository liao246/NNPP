`timescale 1ns/1ps

// Unit testbench for fc_layer, parameterised for FC1 (196 -> 64, 16 lanes).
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
    logic        [7:0]  act_mem    [0:N_IN-1];     // the "image" this layer reads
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
        else     act_data <= {1'b0, act_mem[act_addr]};   // zero-extend, never sign-extend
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

    // watchdog -- FC1 is ~801 cycles (8 us), so this allows many runs
    localparam int TIMEOUT_NS = 500_000;
    initial begin
        #TIMEOUT_NS;
        $fatal(1, "Testbench timed out after %0d ns", TIMEOUT_NS);
    end

    // ---------------------------- helper tasks -------------------------------

    // Pulse start for one cycle and wait for done, counting cycles in between.
    // The bounded wait means a hung DUT fails here instead of hanging forever.
    task automatic run_layer (output int cycles);
        cycles = 0;
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        while (!done) begin
            @(negedge clk);
            cycles++;
            if (cycles > 5000) $fatal(1, "run_layer: done never asserted");
        end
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

    // ------------------------------ stimulus ---------------------------------
    initial begin
        int cycles;

        rst   = 1'b1;
        start = 1'b0;

        for (int i = 0; i < N_IN; i++)
            act_mem[i] = (i*11 + 5) % 256;        // varied, spans 0..255

        // Reset is synchronous, so hold it across two rising edges.
        repeat (2) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // Safe to build the reference here: time has advanced, so every time-0
        // initial block (including all 16 rom_loader blocks) has finished.
        compute_reference();

        // GOTCHA if you ever read a ROM back directly: rom.sv declares
        // "logic [DATA_W-1:0] memory", i.e. UNSIGNED. Reading memory[a] into a
        // signed comparison zero-extends it, so a stored -50 reads back as 206.
        // Wrap it in $signed(...) when comparing.

        // TODO 1: reset state -- busy and done should both be low here.

        // TODO 2: start handshake -- after one start pulse, busy should go high
        //         and done should stay low until the run finishes.

        // TODO 3: THE MAIN TEST. Run the layer and compare all N_OUT outputs
        //         against exp_acc[]. A wrong lane-to-slot mapping shows up as
        //         values that are correct but in the wrong positions, so check
        //         every index rather than spot-checking a few.

        // TODO 4: cycle count. FC1 should take
        //             NUM_BATCHES * (1 CLEAR + 2 FILL + N_IN ACC + 1 CAPTURE) + 1 DONE
        //           = 4 * 200 + 1 = 801 cycles.
        //         A count that is off by a multiple of NUM_BATCHES usually means
        //         a FILL state was added or dropped.

        // TODO 5: done must be a ONE-cycle pulse, not a level. digit_top samples
        //         it in FC1_WAIT; a level that stays high would retrigger.

        // TODO 6: back-to-back runs. Start a second time without an intervening
        //         reset and confirm the results are identical. This is what
        //         catches a batch counter that never gets cleared.

        // TODO 7: act_addr must always stay within 0..N_IN-1. Easiest as a
        //         concurrent monitor running the whole simulation rather than a
        //         check at one point in time.

        // TODO 8 (needs a SECOND DUT instance -- parameters are fixed at
        //         elaboration): FC2 geometry, N_IN=64, N_OUT=10, LANES=16.
        //         NUM_BATCHES becomes 1 and the single batch is PARTIAL: lanes
        //         10..15 still compute, but must not write into acc_out[0..9].
        //         Give that instance its own activation memory model.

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
