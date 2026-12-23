`timescale 1ns/1ps

// Top-level testbench for digit_top.
//
// The other testbenches use made-up numbers. This one uses the real trained
// weights and the 20 real test images, and compares the RTL against the answers
// written by sw/golden_model.py (data/ref_img0.txt to data/ref_img19.txt).

module tb_digit_top;

    localparam int N_IN    = 196;
    localparam int HIDDEN  = 64;
    localparam int N_CLASS = 10;
    localparam int NTEST   = 20;

    // Folder that holds the ref_img*.txt files. run_tb.ps1 copies them here.
    // In the Vivado GUI, change this to the full path of the project's data folder.
    parameter string REF_DIR = "data";

    logic clk;
    logic rst;
    logic start;
    logic [$clog2(NTEST)-1:0] img_idx;
    logic busy;
    logic done;
    logic [3:0] pred_digit;
    logic correct;

    digit_top #(
        .N_IN(N_IN),
        .HIDDEN(HIDDEN),
        .N_CLASS(N_CLASS),
        .NTEST(NTEST)
    ) dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .img_idx(img_idx),
        .busy(busy),
        .done(done),
        .pred_digit(pred_digit),
        .correct(correct)
    );

    // 100 MHz clock: 5 ns low, then 5 ns high.
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // ---------------- expected answers from the Python model -----------------
    int ref_acc1 [0:NTEST-1][0:HIDDEN-1];     // FC1 sums
    int ref_a1   [0:NTEST-1][0:HIDDEN-1];     // FC1 sums after requant + ReLU
    int ref_acc2 [0:NTEST-1][0:N_CLASS-1];    // FC2 scores
    int ref_pred [0:NTEST-1];                 // predicted digit

    // The testbench's own copy of the true labels.
    logic [3:0] exp_label [0:NTEST-1];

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

    // watchdog -- one image is about 9 us and this testbench runs about 30
    localparam int TIMEOUT_NS = 1_000_000;
    initial begin
        #TIMEOUT_NS;
        $fatal(1, "Testbench timed out after %0d ns", TIMEOUT_NS);
    end

    // ---------------------------- helper tasks -------------------------------

    // Read one number from an open file. Stop if the file is too short.
    task automatic read_number (input int fd, output int value);
        int items_read;
        items_read = $fscanf(fd, "%d", value);
        if (items_read != 1) $fatal(1, "A ref_img file ended too early");
    endtask

    // Each file has one number per line, in this order:
    // 64 FC1 sums, 64 activations, 10 FC2 scores, 1 prediction.
    task automatic load_reference_files ();
        int fd;
        string file_name;
        for (int img = 0; img < NTEST; img++) begin
            file_name = $sformatf("%s/ref_img%0d.txt", REF_DIR, img);
            fd = $fopen(file_name, "r");
            if (fd == 0) $fatal(1, "Could not open %s", file_name);

            for (int i = 0; i < HIDDEN; i++)  read_number(fd, ref_acc1[img][i]);
            for (int i = 0; i < HIDDEN; i++)  read_number(fd, ref_a1[img][i]);
            for (int i = 0; i < N_CLASS; i++) read_number(fd, ref_acc2[img][i]);
            read_number(fd, ref_pred[img]);

            $fclose(fd);
        end
        $readmemh("labels.hex", exp_label);
    endtask

    // Choose an image and hold start high for exactly one clock cycle.
    task automatic pulse_start (input int img);
        @(negedge clk);
        img_idx = img;
        start   = 1'b1;
        @(negedge clk);
        start   = 1'b0;
    endtask

    // Wait for done and count the cycles. The limit means a stuck DUT stops the
    // test here instead of running forever.
    //
    // done stays high until the next start, so only call this after pulse_start.
    // By then done has already gone low again.
    task automatic wait_done (output int cycles);
        cycles = 0;
        while (done !== 1'b1) begin
            @(negedge clk);
            cycles++;
            if (cycles > 5000) $fatal(1, "wait_done: done never went high");
        end
    endtask

    // One complete run: start it, then wait for it to finish.
    task automatic run_image (input int img, output int cycles);
        pulse_start(img);
        wait_done(cycles);
    endtask

    // Compare every stage of the design against the Python model. The stages are
    // checked in order, so the FIRST failure shows which stage went wrong.
    task automatic check_image (input string run_name, input int img);
        for (int i = 0; i < HIDDEN; i++) begin
            check($sformatf("%s_img%0d_acc1_%0d", run_name, img, i),
                  ref_acc1[img][i], dut.acc_out[i]);
        end
        for (int i = 0; i < HIDDEN; i++) begin
            // $signed because a slice of requant_r is unsigned
            check($sformatf("%s_img%0d_a1_%0d", run_name, img, i),
                  ref_a1[img][i], $signed(dut.requant_r[i*8 +: 8]));
        end
        for (int i = 0; i < N_CLASS; i++) begin
            check($sformatf("%s_img%0d_acc2_%0d", run_name, img, i),
                  ref_acc2[img][i], dut.acc_out2[i]);
        end
        check($sformatf("%s_img%0d_pred", run_name, img), ref_pred[img], pred_digit);
        check($sformatf("%s_img%0d_correct", run_name, img),
              (ref_pred[img] == exp_label[img]), correct);
    endtask

    // ------------------------------ stimulus ---------------------------------
    initial begin
        int cycles;
        int busy_low_count;
        int not_held_count;

        rst     = 1'b1;
        start   = 1'b0;
        img_idx = 0;

        load_reference_files();

        // Reset is synchronous, so hold it across two rising edges.
        repeat (2) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // ---- Test 1: reset ----
        check("reset_busy", 0, busy);
        check("reset_done", 0, done);
        check("reset_pred", 0, pred_digit);
        check("reset_correct", 0, correct);
        $display("Test 1 (reset) finished, errors so far = %0d", errors);

        // ---- Test 2: all 20 images, compared with the Python model ----
        // There is no reset between images, just like on the board.
        for (int img = 0; img < NTEST; img++) begin
            run_image(img, cycles);
            check_image("golden", img);
            $display("  image %0d: label=%0d, predicted=%0d, %0d cycles",
                     img, exp_label[img], pred_digit, cycles);
        end
        $display("Test 2 (all images) finished, errors so far = %0d", errors);

        // ---- Test 3: busy and done ----
        // busy must be high for the whole run. After that, done and the answer
        // must stay on the outputs until the next start.
        pulse_start(14);
        check("done_low_after_start", 0, done);
        busy_low_count = 0;
        cycles = 0;
        while (done !== 1'b1) begin
            if (busy !== 1'b1) busy_low_count++;
            @(negedge clk);
            cycles++;
            if (cycles > 5000) $fatal(1, "test 3: done never went high");
        end
        check("busy_high_whole_run", 0, busy_low_count);
        check("busy_low_when_done", 0, busy);

        not_held_count = 0;
        repeat (50) begin
            @(negedge clk);
            if (done !== 1'b1 || pred_digit !== ref_pred[14] || correct !== 1'b1) begin
                not_held_count++;
            end
        end
        check("result_held_after_done", 0, not_held_count);
        $display("Test 3 (busy and done) finished, errors so far = %0d", errors);

        // ---- Test 4: correct must be able to go low ----
        // The network gets all 20 stored images right, so correct is 1 in every
        // other test. Put a wrong label in the ROM to make it 0.
        dut.label_rom.memory[6] = exp_label[6] + 1;
        run_image(6, cycles);
        check("wrong_label_pred", ref_pred[6], pred_digit);
        check("wrong_label_correct", 0, correct);
        dut.label_rom.memory[6] = exp_label[6];      // put the real label back
        $display("Test 4 (wrong label) finished, errors so far = %0d", errors);

        // ---- Test 5: inputs change in the middle of a run ----
        // Start image 4, then ask for image 17 while busy. Do it once during FC1
        // and once during FC2. Both requests must be ignored.
        pulse_start(4);
        repeat (300) @(negedge clk);     // FC1 is running
        pulse_start(17);
        repeat (538) @(negedge clk);     // FC2 is running
        check("fc2_running_in_test_5", 1, dut.fc2_busy);
        pulse_start(17);
        wait_done(cycles);
        check_image("change_mid_run", 4);
        $display("Test 5 (inputs mid-run) finished, errors so far = %0d", errors);

        // ---- Test 6: img_idx too large ----
        // img_idx has 5 bits, so it can go up to 31, but there are only 20
        // images. Anything above 19 must select image 19.
        run_image(20, cycles);           // first illegal value
        check_image("idx_20", 19);
        run_image(0, cycles);            // a different image in between
        run_image(31, cycles);           // largest possible value
        check_image("idx_31", 19);
        $display("Test 6 (img_idx too large) finished, errors so far = %0d", errors);

        // ---- Test 7: reset in the middle of a run ----
        // The last run left pred_digit = 9 and correct = 1, so we can see the
        // reset clear them.
        pulse_start(8);
        repeat (840) @(negedge clk);     // FC2 is running
        check("fc2_running_in_test_7", 1, dut.fc2_busy);
        rst = 1'b1;
        @(negedge clk);
        rst = 1'b0;
        check("mid_reset_busy", 0, busy);
        check("mid_reset_done", 0, done);
        check("mid_reset_pred", 0, pred_digit);
        check("mid_reset_correct", 0, correct);

        // The next run must work normally.
        run_image(11, cycles);
        check_image("after_mid_reset", 11);
        $display("Test 7 (reset mid-run) finished, errors so far = %0d", errors);

        // ------------------------------ summary ------------------------------
        $display("");
        $display("---------------------------------------------");
        if (errors == 0)
            $display("PASS: tb_digit_top -- %0d checks, 0 failures", checks_run);
        else
            $display("FAIL: tb_digit_top -- %0d checks, %0d failures", checks_run, errors);
        $display("---------------------------------------------");

        if (errors != 0) $fatal(2, "tb_digit_top: %0d error(s)", errors);
        $finish;
    end

endmodule
