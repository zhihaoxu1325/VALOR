.option arch, +v
.section .text
.global _start, loop_start, loop_end
_start:
 li t0,0x6600
 csrs mstatus,t0
 vsetvli t0,zero,e32,LM,ta,ma
 la s0,report
 sd t0,0(s0)
 li s1,K
 li s2,REPEAT
 la s3,first
 la s4,second
 la s5,result
 csrr s6,minstret
loop_start:
 mv t1,s1
 mv t2,s3
 mv t3,s4
 fmv.w.x fa0,zero
inner:
 vsetvli t0,t1,e32,LM,ta,ma
 vle32.v v8,(t2)
 vle32.v v16,(t3)
 vfmul.vv v8,v8,v16
 vfmv.s.f v24,fa0
 vfredusum.vs v24,v8,v24
 vfmv.f.s fa0,v24
 slli t4,t0,2
 add t2,t2,t4
 add t3,t3,t4
 sub t1,t1,t0
 bnez t1,inner
 fsw fa0,0(s5)
 addi s2,s2,-1
 bnez s2,loop_start
loop_end:
 csrr s7,minstret
 sub s7,s7,s6
 nop
 sd s7,8(s0)
 lw t0,0(s5)
 sd t0,16(s0)
 sd t1,24(s0)
 csrr t1,vl
 sd t1,32(s0)
 la a1,req
 la a2,tohost
 fence
 sd a1,0(a2)
 la a3,fromhost
wait1:
 ld a0,0(a3)
 beqz a0,wait1
 li a0,1
 sd a0,0(a2)
halt: j halt
.section .data
.balign 64
.global tohost,fromhost
tohost: .dword 0
.balign 64
fromhost: .dword 0
.balign 64
req: .dword 64,1,report,40,0,0,0,0
report: .zero 40
result: .zero 8
first: .fill K,4,0x3fc00000
second: .fill K,4,0x3f000000
