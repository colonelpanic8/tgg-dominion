.syntax unified
.arch armv7-a
.text
.arm
.global _start
.type _start, %function
_start:
    mov r0, sp
    mov r1, #0
    ldr r2, =main - (1f + 8)
1:  add r2, pc, r2
    adr r3, structors
    b __libc_init
.align 2
structors:
    .word 0, 0, 0
