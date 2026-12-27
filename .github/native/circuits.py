"""Writes small circuits, each heavy in one kind of work, to the project at argv[1]."""
import os, sys
P = sys.argv[1]
os.makedirs(f"{P}/src", exist_ok=True)
open(f"{P}/Veryl.toml", "w", newline="\n").write("""[project]
name    = "speed"
version = "0.1.0"

[build]
clock_type = "posedge"
reset_type = "async_low"
sources    = ["src"]
""")
K = {
'alu':(64,1500000,'''
    var a: logic<32>; var b: logic<32>; var y: logic<32>;
    always_comb {
        case s[34:32] {
            3'd0: y = a + b;
            3'd1: y = a - b;
            3'd2: y = a ^ b;
            3'd3: y = (a & b) | (a << 3);
            3'd4: y = a >> b[4:0];
            3'd5: y = a << b[4:0];
            3'd6: y = if a <: b ? a : b;
            default: y = {a[15:0], b[31:16]};
        }
    }
    always_ff {
        if_reset { a = SEED; b = 32'h9e3779b9; }
        else { a = y ^ s[31:0]; b = b + y; }
    }
    assign h = {a, b};'''),
'fsm':(128,800000,'''
    var st: logic<4>; var n: logic<16>; var x: logic<16>; var z: logic<16>;
    always_ff {
        if_reset { st = 0; n = SEED[15:0]; x = 0; z = 0; }
        else {
            case st {
                4'd0: if s[0] { st = 4'd1; n = n + 1; } else { x = x + n; }
                4'd1: if s[3:2] == 2'd0 { st = 4'd2; } else if s[5] { st = 4'd3; z = z ^ x; }
                4'd2: if n[2:0] == 3'd0 { st = 4'd4; x = x << 1; } else { n = n + 3; }
                4'd3: if x >: z { st = 4'd5; x = x - z; } else { st = 4'd0; z = z - 1; }
                4'd4: if s[9] { st = 4'd6; } else { n = n ^ s[15:0]; }
                4'd5: if s[11:10] != 2'd3 { z = z + n; } else { st = 4'd0; }
                default: { st = 4'd0; x = x ^ {n[7:0], z[7:0]}; }
            }
        }
    }
    assign h = {12'd0, st, n, x, z};'''),
'wide':(32,1500000,'''
    var a: logic<512>; var b: logic<512>; var t: logic<512>;
    always_comb { t = a ^ (b << 13) ^ (b >> 7); }
    always_ff {
        if_reset { a = {SEED repeat 16}; b = 512'd1; }
        else { a = t + b; b = if s[0] ? t : (b | a) ^ {s repeat 8}; }
    }
    assign h = a[63:0] ^ a[127:64] ^ a[319:256] ^ b[511:448];'''),
'mid':(64,1200000,'''
    var a: logic<128>; var b: logic<100>; var t: logic<128>;
    always_comb { t = a * {64'd0, s} + {28'd0, b}; }
    always_ff {
        if_reset { a = {SEED repeat 4}; b = 100'd1; }
        else { a = t ^ (a >> s[6:0]); b = if t[99:0] >: b ? t[99:0] - b : b << s[2:0]; }
    }
    assign h = a[63:0] ^ a[127:64] ^ b[63:0];'''),
'muldiv':(64,2000000,'''
    var a: logic<64>; var b: logic<64>; var c: logic<32>;
    always_ff {
        if_reset { a = {SEED, SEED}; b = 64'd3; c = SEED; }
        else { a = a * (s | 64'd1) + 64'd1; b = b ^ (a / {32'd0, s[31:1], 1'b1}); c = c + (a[31:0] % {16'd0, s[15:1], 1'b1}); }
    }
    assign h = a ^ b ^ {32'd0, c};'''),
'mem':(16,8000000,'''
    var m: logic<64> [4096]; var r: logic<64>; var w: logic<64>;
    always_ff { if s[0] { m[s[24:13]] = r + s; } }
    always_ff {
        if_reset { r = {SEED, SEED}; w = 0; }
        else { r = m[s[40:29]] ^ w; w = w + (r >> 5) + 64'd7; }
    }
    assign h = r ^ w;'''),
'idle':(256,1200000,'''
    var a: logic<32>; var b: logic<32>; var c: logic<32>; var en: logic;
    assign en = s[63:56] == SEED[7:0];
    always_ff {
        if_reset { a = SEED; b = 0; c = 0; }
        else if en { a = a + s[31:0]; b = b ^ (a << 3); c = c + b; }
    }
    assign h = {a, b ^ c};'''),
}
for k,(n,cyc,body) in K.items():
    open(f'{P}/src/{k}.veryl', "w", newline="\n").write(f'''module {k}_unit #(
    param SEED: bit<32> = 1,
) (
    clk: input  clock    ,
    rst: input  reset    ,
    s  : input  logic<64>,
    h  : output logic<64>,
) {{{body}
}}

module {k}_top (
    clk: input  clock    ,
    rst: input  reset    ,
    sum: output logic<64>,
) {{
    var s: logic<64>;
    always_ff {{
        if_reset {{ s = 64'h0123_4567_89ab_cdef; }}
        else {{
            var t: logic<64>;
            t = s ^ (s << 13);
            t = t ^ (t >> 7);
            s = t ^ (t << 17);
        }}
    }}
    var h: logic<64> [{n}];
    var x: logic<64> [{n+1}];
    assign x[0] = 0;
    for i in 0..{n}: g {{
        inst u: {k}_unit #( SEED: 32'h1234_5678 + i * 32'h0101_0101 ) ( clk, rst, s: s ^ (s << (i % 31)), h: h[i] );
        assign x[i + 1] = x[i] ^ h[i];
    }}
    always_ff {{
        if_reset {{ sum = 0; }} else {{ sum = {{sum[62:0], sum[63]}} ^ x[{n}]; }}
    }}
}}

#[test(speed_{k})]
module speed_{k} {{
    inst clk: $tb::clock_gen;
    inst rst: $tb::reset_gen ( clk );
    var sum: logic<64>;
    inst dut: {k}_top ( clk, rst, sum );
    initial {{
        rst.assert();
        clk.next({cyc});
        $display("{k} %x", sum);
        $assert(sum != 0);
        $finish();
    }}
}}
''')
