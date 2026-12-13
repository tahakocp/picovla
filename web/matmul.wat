;; y = x W^T + b for web/model.js, f32 with 128-bit SIMD.
;; x: T rows, W: m rows, both with row stride n4 floats (n padded to a multiple
;; of 4 with zeros), so the inner loop never needs a scalar tail. All pointers
;; are byte offsets into the exported memory.
(module
  (memory (export "mem") 1)

  (func $hsum (param $v v128) (result f32)
    (f32.add
      (f32.add (f32x4.extract_lane 0 (local.get $v)) (f32x4.extract_lane 1 (local.get $v)))
      (f32.add (f32x4.extract_lane 2 (local.get $v)) (f32x4.extract_lane 3 (local.get $v)))))

  (func $dot (param $a i32) (param $b i32) (param $nb i32) (result f32)
    (local $i i32) (local $acc v128)
    (loop $l
      (local.set $acc (f32x4.add (local.get $acc)
        (f32x4.mul (v128.load (i32.add (local.get $a) (local.get $i)))
                   (v128.load (i32.add (local.get $b) (local.get $i))))))
      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 16))) (local.get $nb))))
    (call $hsum (local.get $acc)))

  ;; 2 rows x 4 outputs per tile: each x and w vector loaded is used 4 or 2 times.
  (func (export "mm") (param $x i32) (param $T i32) (param $n4 i32) (param $w i32) (param $b i32) (param $m i32) (param $y i32)
    (local $nb i32) (local $t i32) (local $o i32) (local $i i32)
    (local $x0 i32) (local $x1 i32) (local $w0 i32) (local $w1 i32) (local $w2 i32) (local $w3 i32) (local $yo i32) (local $mb i32)
    (local $u v128) (local $v v128) (local $p v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local $c0 v128) (local $c1 v128) (local $c2 v128) (local $c3 v128)
    (local $bo f32)
    (local.set $nb (i32.shl (local.get $n4) (i32.const 2)))
    (local.set $mb (i32.shl (local.get $m) (i32.const 2)))
    (block $tdone
      (loop $tl
        (br_if $tdone (i32.ge_s (i32.add (local.get $t) (i32.const 1)) (local.get $T)))
        (local.set $x0 (i32.add (local.get $x) (i32.mul (local.get $t) (local.get $nb))))
        (local.set $x1 (i32.add (local.get $x0) (local.get $nb)))
        (local.set $o (i32.const 0))
        (block $odone
          (loop $ol
            (br_if $odone (i32.ge_s (i32.add (local.get $o) (i32.const 3)) (local.get $m)))
            (local.set $w0 (i32.add (local.get $w) (i32.mul (local.get $o) (local.get $nb))))
            (local.set $w1 (i32.add (local.get $w0) (local.get $nb)))
            (local.set $w2 (i32.add (local.get $w1) (local.get $nb)))
            (local.set $w3 (i32.add (local.get $w2) (local.get $nb)))
            (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (v128.const i32x4 0 0 0 0))
            (local.set $a2 (v128.const i32x4 0 0 0 0)) (local.set $a3 (v128.const i32x4 0 0 0 0))
            (local.set $c0 (v128.const i32x4 0 0 0 0)) (local.set $c1 (v128.const i32x4 0 0 0 0))
            (local.set $c2 (v128.const i32x4 0 0 0 0)) (local.set $c3 (v128.const i32x4 0 0 0 0))
            (local.set $i (i32.const 0))
            (loop $il
              (local.set $u (v128.load (i32.add (local.get $x0) (local.get $i))))
              (local.set $v (v128.load (i32.add (local.get $x1) (local.get $i))))
              (local.set $p (v128.load (i32.add (local.get $w0) (local.get $i))))
              (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (local.get $p) (local.get $u))))
              (local.set $c0 (f32x4.add (local.get $c0) (f32x4.mul (local.get $p) (local.get $v))))
              (local.set $p (v128.load (i32.add (local.get $w1) (local.get $i))))
              (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (local.get $p) (local.get $u))))
              (local.set $c1 (f32x4.add (local.get $c1) (f32x4.mul (local.get $p) (local.get $v))))
              (local.set $p (v128.load (i32.add (local.get $w2) (local.get $i))))
              (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (local.get $p) (local.get $u))))
              (local.set $c2 (f32x4.add (local.get $c2) (f32x4.mul (local.get $p) (local.get $v))))
              (local.set $p (v128.load (i32.add (local.get $w3) (local.get $i))))
              (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (local.get $p) (local.get $u))))
              (local.set $c3 (f32x4.add (local.get $c3) (f32x4.mul (local.get $p) (local.get $v))))
              (br_if $il (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 16))) (local.get $nb))))
            (local.set $yo (i32.add (local.get $y) (i32.shl (i32.add (i32.mul (local.get $t) (local.get $m)) (local.get $o)) (i32.const 2))))
            (local.set $w0 (i32.add (local.get $b) (i32.shl (local.get $o) (i32.const 2))))
            (f32.store offset=0 (local.get $yo) (f32.add (call $hsum (local.get $a0)) (f32.load offset=0 (local.get $w0))))
            (f32.store offset=4 (local.get $yo) (f32.add (call $hsum (local.get $a1)) (f32.load offset=4 (local.get $w0))))
            (f32.store offset=8 (local.get $yo) (f32.add (call $hsum (local.get $a2)) (f32.load offset=8 (local.get $w0))))
            (f32.store offset=12 (local.get $yo) (f32.add (call $hsum (local.get $a3)) (f32.load offset=12 (local.get $w0))))
            (local.set $yo (i32.add (local.get $yo) (local.get $mb)))
            (f32.store offset=0 (local.get $yo) (f32.add (call $hsum (local.get $c0)) (f32.load offset=0 (local.get $w0))))
            (f32.store offset=4 (local.get $yo) (f32.add (call $hsum (local.get $c1)) (f32.load offset=4 (local.get $w0))))
            (f32.store offset=8 (local.get $yo) (f32.add (call $hsum (local.get $c2)) (f32.load offset=8 (local.get $w0))))
            (f32.store offset=12 (local.get $yo) (f32.add (call $hsum (local.get $c3)) (f32.load offset=12 (local.get $w0))))
            (local.set $o (i32.add (local.get $o) (i32.const 4)))
            (br $ol)))
        ;; leftover outputs when m is not a multiple of 4
        (block $rdone
          (loop $rl
            (br_if $rdone (i32.ge_s (local.get $o) (local.get $m)))
            (local.set $w0 (i32.add (local.get $w) (i32.mul (local.get $o) (local.get $nb))))
            (local.set $bo (f32.load (i32.add (local.get $b) (i32.shl (local.get $o) (i32.const 2)))))
            (local.set $yo (i32.add (local.get $y) (i32.shl (i32.add (i32.mul (local.get $t) (local.get $m)) (local.get $o)) (i32.const 2))))
            (f32.store (local.get $yo) (f32.add (call $dot (local.get $x0) (local.get $w0) (local.get $nb)) (local.get $bo)))
            (f32.store (i32.add (local.get $yo) (local.get $mb)) (f32.add (call $dot (local.get $x1) (local.get $w0) (local.get $nb)) (local.get $bo)))
            (local.set $o (i32.add (local.get $o) (i32.const 1)))
            (br $rl)))
        (local.set $t (i32.add (local.get $t) (i32.const 2)))
        (br $tl)))
    ;; last row when T is odd
    (if (i32.lt_s (local.get $t) (local.get $T))
      (then
        (local.set $x0 (i32.add (local.get $x) (i32.mul (local.get $t) (local.get $nb))))
        (local.set $o (i32.const 0))
        (block $ldone
          (loop $ll
            (br_if $ldone (i32.ge_s (local.get $o) (local.get $m)))
            (f32.store
              (i32.add (local.get $y) (i32.shl (i32.add (i32.mul (local.get $t) (local.get $m)) (local.get $o)) (i32.const 2)))
              (f32.add (call $dot (local.get $x0) (i32.add (local.get $w) (i32.mul (local.get $o) (local.get $nb))) (local.get $nb))
                       (f32.load (i32.add (local.get $b) (i32.shl (local.get $o) (i32.const 2))))))
            (local.set $o (i32.add (local.get $o) (i32.const 1)))
            (br $ll)))))))
