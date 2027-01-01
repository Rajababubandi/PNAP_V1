# Cocotb test for spec v9 — replace test/test.py in the Tiny Tapeout repo.
# Checks the worked example end to end (h1=[4,0,1], h2=[3,1], y=5) and the
# TAP IDCODE register (0x13210B4B). Mirrors the Vivado testbench that passed
# ALL PASS on 29 Dec 2026.
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, Timer


async def write_byte(dut, addr, data):
    """One streamed 4-bit value: addr 0=load X, 1=weight, 2=bias+finalise."""
    await FallingEdge(dut.clk)
    dut.ui_in.value = data & 0xF          # TRST_n=0, TAP held in reset
    dut.uio_in.value = (1 << 3) | addr    # WR=1
    await FallingEdge(dut.clk)            # posedge in between captured it
    dut.uio_in.value = 0


async def read_value(dut, addr):
    await FallingEdge(dut.clk)
    dut.uio_in.value = (1 << 6) | addr    # READ_EN=1
    await Timer(1, units="ns")
    value = int(dut.uo_out.value) & 0xF
    await FallingEdge(dut.clk)
    dut.uio_in.value = 0
    return value


async def tap_cycle(dut, tms, tdi):
    dut.ui_in.value = (tms << 6) | (tdi << 5) | (1 << 4)  # TRST_n=1, TCK=0
    await Timer(100, units="ns")
    dut.ui_in.value = (1 << 7) | (tms << 6) | (tdi << 5) | (1 << 4)
    await Timer(100, units="ns")
    dut.ui_in.value = (tms << 6) | (tdi << 5) | (1 << 4)
    await Timer(100, units="ns")


@cocotb.test()
async def test_project(dut):
    clock = Clock(dut.clk, 10, units="us")
    cocotb.start_soon(clock.start())

    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 10)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)

    # x = [2, -1, 3]; every neuron y = relu(sum(x*w) + b)
    for value in (2, -1, 3):
        await write_byte(dut, 0, value)
    neurons = [
        ([1, 2, 1], 1),    # N1 -> 4
        ([-1, 1, 0], 0),   # N2 -> 0
        ([1, 0, -1], 2),   # N3 -> 1
        ([1, 1, 0], -1),   # N4 -> 3
        ([0, 2, 1], 0),    # N5 -> 1
        ([2, 1], -2),      # N6 -> 5
    ]
    for weights, bias in neurons:
        for w in weights:
            await write_byte(dut, 1, w)
        await write_byte(dut, 2, bias)

    expected = [4, 0, 1, 3, 1, 5]  # h1[0..2], h2[0..1], y
    for addr, exp in enumerate(expected):
        got = await read_value(dut, addr)
        assert got == exp, f"read addr {addr}: got {got}, expected {exp}"
    dut._log.info("Inference PASS: h1=[4,0,1] h2=[3,1] y=5")

    # TAP: IDCODE is the default instruction after TAP reset.
    for _ in range(5):
        await tap_cycle(dut, 1, 0)
    await tap_cycle(dut, 0, 0)            # Run-Test/Idle
    await tap_cycle(dut, 1, 0)            # Select-DR
    await tap_cycle(dut, 0, 0)            # Capture-DR
    await tap_cycle(dut, 0, 0)            # Shift-DR
    id_read = 0
    for k in range(32):
        if int(dut.uo_out.value) >> 7 & 1:
            id_read |= 1 << k
        await tap_cycle(dut, 1 if k == 31 else 0, 0)
    await tap_cycle(dut, 1, 0)            # Update-DR
    await tap_cycle(dut, 0, 0)            # Run-Test/Idle
    assert id_read == 0x13210B4B, f"IDCODE got {id_read:#010x}"
    dut._log.info("TAP IDCODE PASS: 0x13210B4B")
