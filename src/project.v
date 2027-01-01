// tt_um_raja_dft_mlp_mac
// MLP 3 -> 3 -> 2 -> 1, fully connected. EVERY neuron implements:
//     y = relu( x0*w0 + x1*w1 + ... + b )
// 4-bit signed inputs/weights/bias (ui_in[3:0]), ReLU output saturates 0..15.
// One shared MAC (multiplier + accumulator), time-multiplexed over 6 neurons;
// weights and bias streamed in per neuron, not stored.
// DFT: scanable flop register right before every neuron layer:
//   x reg 3x4b, h1 reg 3x4b, h2 reg 2x4b, y reg 4b = 36-flop scan chain.
// TAP (IEEE 1149.1): ui_in[7]=TCK [6]=TMS [5]=TDI [4]=TRST_n, TDO uo_out[7].
//   IDCODE=0001 (0x13210B4B), STATUS=0010, SCAN=0011 (36-flop chain), BYPASS=1111.
// Protocol: uio_in[2:0] addr 0=load X,1=stream W,2=bias+finalise,3=CTRL;
//   uio_in[3] wr, [4] scan_en, [5] scan_in, [6] read_en;
//   read addr 0..2=h1, 3..4=h2, 5=y on uo_out[3:0].

`default_nettype none

module tt_um_raja_dft_mlp_mac (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);
    wire [2:0] addr    = uio_in[2:0];
    wire       wr      = uio_in[3];
    wire       scan_en = uio_in[4];
    wire       scan_in = uio_in[5];
    wire       read_en = uio_in[6];
    wire signed [3:0] data_s = ui_in[3:0];

    reg [35:0] scan_regs; // {y, h2[1],h2[0], h1[2],h1[1],h1[0], x[2],x[1],x[0]} x 4b
    reg [1:0] x_ptr, w_ptr;
    reg [2:0] neuron_ptr;
    reg signed [9:0] acc;
    reg done;

    // source operand x_i for the current neuron (signed 5-bit)
    reg signed [4:0] src;
    always @* begin
        if (neuron_ptr < 3) begin
            case (w_ptr)
                2'd0: src = {{1{scan_regs[3]}},  scan_regs[3:0]};
                2'd1: src = {{1{scan_regs[7]}},  scan_regs[7:4]};
                default: src = {{1{scan_regs[11]}}, scan_regs[11:8]};
            endcase
        end else if (neuron_ptr < 5) begin
            case (w_ptr)  // h1 is unsigned 0..15 after ReLU
                2'd0: src = {1'b0, scan_regs[15:12]};
                2'd1: src = {1'b0, scan_regs[19:16]};
                default: src = {1'b0, scan_regs[23:20]};
            endcase
        end else begin
            src = (w_ptr == 0) ? {1'b0, scan_regs[27:24]}
                               : {1'b0, scan_regs[31:28]};
        end
    end

    // THE NEURON LOGIC: acc += x_i * w_i ;  y = relu(acc + b)
    wire signed [9:0] prod   = src * data_s;
    wire signed [9:0] biased = acc + {{6{data_s[3]}}, data_s};
    wire [3:0] relu_out = (biased <= 0)  ? 4'd0 :
                          (biased > 15)  ? 4'd15 : biased[3:0];

    wire tap_tdo, tap_shift, tap_scan_req, tap_scan_tdi;
    wire [7:0] status_reg = {done, neuron_ptr, scan_regs[32], scan_en, x_ptr};
    tap_controller tap (
        .tck(ui_in[7]), .tms(ui_in[6]), .tdi(ui_in[5]), .trst_n(ui_in[4]),
        .status_in(status_reg), .scan_out(scan_regs[35]),
        .tdo(tap_tdo), .shift_active(tap_shift),
        .scan_shift_req(tap_scan_req), .scan_tdi(tap_scan_tdi));
    reg req_sync, req_prev;
    always @(posedge clk) begin
        req_sync <= tap_scan_req;
        req_prev <= req_sync;
    end
    wire tap_shift_pulse = req_sync ^ req_prev;

    always @(posedge clk) begin
        if (!rst_n) begin
            scan_regs <= 36'd0;
            x_ptr <= 0; w_ptr <= 0; neuron_ptr <= 0; acc <= 0; done <= 0;
        end else if (tap_shift_pulse) begin
            scan_regs <= {scan_regs[34:0], tap_scan_tdi};
        end else if (scan_en) begin
            scan_regs <= {scan_regs[34:0], scan_in};
        end else if (wr && ena) begin
            case (addr)
                3'd0: begin
                    case (x_ptr)
                        2'd0: scan_regs[3:0]   <= ui_in[3:0];
                        2'd1: scan_regs[7:4]   <= ui_in[3:0];
                        default: scan_regs[11:8] <= ui_in[3:0];
                    endcase
                    x_ptr <= (x_ptr == 2) ? 2'd0 : x_ptr + 2'd1;
                end
                3'd1: begin
                    acc <= acc + prod;          // y += x * w
                    w_ptr <= w_ptr + 2'd1;
                end
                3'd2: begin                     // y = relu(acc + b)
                    case (neuron_ptr)
                        3'd0: scan_regs[15:12] <= relu_out;
                        3'd1: scan_regs[19:16] <= relu_out;
                        3'd2: scan_regs[23:20] <= relu_out;
                        3'd3: scan_regs[27:24] <= relu_out;
                        3'd4: scan_regs[31:28] <= relu_out;
                        3'd5: scan_regs[35:32] <= relu_out;
                        default: ;
                    endcase
                    acc <= 0; w_ptr <= 0;
                    if (neuron_ptr == 3'd5) begin
                        neuron_ptr <= 0; done <= 1;
                    end else neuron_ptr <= neuron_ptr + 3'd1;
                end
                3'd3: if (ui_in[0]) begin
                    x_ptr <= 0; w_ptr <= 0; neuron_ptr <= 0; acc <= 0; done <= 0;
                end
                default: ;
            endcase
        end
    end

    reg [3:0] read_data;
    always @* begin
        case (addr)
            3'd0: read_data = scan_regs[15:12];
            3'd1: read_data = scan_regs[19:16];
            3'd2: read_data = scan_regs[23:20];
            3'd3: read_data = scan_regs[27:24];
            3'd4: read_data = scan_regs[31:28];
            default: read_data = scan_regs[35:32];
        endcase
    end

    assign uo_out  = tap_shift ? {tap_tdo, 4'b0000, done, neuron_ptr[1:0]}
                   : scan_en   ? {scan_regs[35], 4'b0000, done, neuron_ptr[1:0]}
                   : read_en   ? {4'b0000, read_data}
                   :             {5'b00000, done, neuron_ptr[1:0]};
    assign uio_out = 8'd0;
    assign uio_oe  = 8'd0;
    wire _unused = &{ena, uio_in[7], 1'b0};
endmodule

`default_nettype wire

// ---------------- TAP controller (IEEE 1149.1) ----------------
// Instructions (4-bit IR): IDCODE=0001, STATUS=0010, BYPASS=1111 (default).
// IDCODE register: 32'h1321_0B4B = version 1, part 0x3210 (3-2-1 MLP),
// manufacturer 0x5A5, LSB=1. STATUS register: 8-bit snapshot captured in
// Capture-DR: {done, neuron_ptr[2:0], y, scan_en, x_ptr[1:0]}.
module tap_controller (
    input  wire       tck,
    input  wire       tms,
    input  wire       tdi,
    input  wire       trst_n,
    input  wire [7:0] status_in,
    input  wire       scan_out,
    output wire       tdo,
    output wire       shift_active,
    output reg        scan_shift_req,
    output reg        scan_tdi
);
    localparam [31:0] IDCODE = 32'h1321_0B4B;
    // TAP states
    localparam TLR=0, RTI=1, SEL_DR=2, CAP_DR=3, SHIFT_DR=4, EXIT1_DR=5,
               PAUSE_DR=6, EXIT2_DR=7, UPDATE_DR=8, SEL_IR=9, CAP_IR=10,
               SHIFT_IR=11, EXIT1_IR=12, PAUSE_IR=13, EXIT2_IR=14, UPDATE_IR=15;
    reg [3:0] state;
    reg [3:0] ir, ir_shift;
    reg [31:0] dr_shift;
    reg bypass_reg;

    always @(posedge tck or negedge trst_n) begin
        if (!trst_n) begin
            state <= TLR; ir <= 4'b0001; ir_shift <= 0; dr_shift <= 0; bypass_reg <= 0;
            scan_shift_req <= 0; scan_tdi <= 0;
        end else begin
            case (state)
                TLR:      state <= tms ? TLR : RTI;
                RTI:      state <= tms ? SEL_DR : RTI;
                SEL_DR:   state <= tms ? SEL_IR : CAP_DR;
                CAP_DR:   state <= tms ? EXIT1_DR : SHIFT_DR;
                SHIFT_DR: state <= tms ? EXIT1_DR : SHIFT_DR;
                EXIT1_DR: state <= tms ? UPDATE_DR : PAUSE_DR;
                PAUSE_DR: state <= tms ? EXIT2_DR : PAUSE_DR;
                EXIT2_DR: state <= tms ? UPDATE_DR : SHIFT_DR;
                UPDATE_DR:state <= tms ? SEL_DR : RTI;
                SEL_IR:   state <= tms ? TLR : CAP_IR;
                CAP_IR:   state <= tms ? EXIT1_IR : SHIFT_IR;
                SHIFT_IR: state <= tms ? EXIT1_IR : SHIFT_IR;
                EXIT1_IR: state <= tms ? UPDATE_IR : PAUSE_IR;
                PAUSE_IR: state <= tms ? EXIT2_IR : PAUSE_IR;
                EXIT2_IR: state <= tms ? UPDATE_IR : SHIFT_IR;
                UPDATE_IR:state <= tms ? SEL_DR : RTI;
                default:  state <= TLR;
            endcase
            if (state == TLR) ir <= 4'b0001;
            if (state == CAP_IR) ir_shift <= 4'b0001;
            if (state == SHIFT_IR) ir_shift <= {tdi, ir_shift[3:1]};
            if (state == UPDATE_IR) ir <= ir_shift;
            if (state == CAP_DR) begin
                case (ir)
                    4'b0001: dr_shift <= IDCODE;
                    4'b0010: dr_shift <= {24'd0, status_in};
                    default: bypass_reg <= 1'b0;
                endcase
            end
            if (state == SHIFT_DR) begin
                case (ir)
                    4'b0001: dr_shift <= {tdi, dr_shift[31:1]};
                    4'b0010: dr_shift <= {24'd0, tdi, dr_shift[7:1]};
                    4'b0011: begin  // SCAN: request one chain shift per TCK
                        scan_tdi <= tdi;
                        scan_shift_req <= ~scan_shift_req;
                    end
                    default: bypass_reg <= tdi;
                endcase
            end
        end
    end

    assign shift_active = (state == SHIFT_DR) || (state == SHIFT_IR);
    assign tdo = (state == SHIFT_IR) ? ir_shift[0] :
                 (ir == 4'b0011) ? scan_out :
                 (ir == 4'b0001 || ir == 4'b0010) ? dr_shift[0] : bypass_reg;
endmodule
