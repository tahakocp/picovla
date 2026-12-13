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
  ;; Row strides are in bytes: xs for x, ws for W, ys for y, so the kernel can
  ;; read one head's columns straight out of a packed qkv buffer.
  (func $mms (export "mms") (param $x i32) (param $xs i32) (param $T i32) (param $n4 i32) (param $w i32) (param $ws i32) (param $b i32) (param $m i32) (param $y i32) (param $ys i32)
    (local $nb i32) (local $t i32) (local $o i32) (local $i i32)
    (local $x0 i32) (local $x1 i32) (local $w0 i32) (local $w1 i32) (local $w2 i32) (local $w3 i32) (local $yo i32) (local $mb i32)
    (local $u v128) (local $v v128) (local $p v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local $c0 v128) (local $c1 v128) (local $c2 v128) (local $c3 v128)
    (local $bo f32)
    (local.set $nb (i32.shl (local.get $n4) (i32.const 2)))
    (local.set $mb (local.get $ys))
    (block $tdone
      (loop $tl
        (br_if $tdone (i32.ge_s (i32.add (local.get $t) (i32.const 1)) (local.get $T)))
        (local.set $x0 (i32.add (local.get $x) (i32.mul (local.get $t) (local.get $xs))))
        (local.set $x1 (i32.add (local.get $x0) (local.get $xs)))
        (local.set $o (i32.const 0))
        (block $odone
          (loop $ol
            (br_if $odone (i32.ge_s (i32.add (local.get $o) (i32.const 3)) (local.get $m)))
            (local.set $w0 (i32.add (local.get $w) (i32.mul (local.get $o) (local.get $ws))))
            (local.set $w1 (i32.add (local.get $w0) (local.get $ws)))
            (local.set $w2 (i32.add (local.get $w1) (local.get $ws)))
            (local.set $w3 (i32.add (local.get $w2) (local.get $ws)))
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
            (local.set $yo (i32.add (i32.add (local.get $y) (i32.mul (local.get $t) (local.get $ys))) (i32.shl (local.get $o) (i32.const 2))))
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
            (local.set $w0 (i32.add (local.get $w) (i32.mul (local.get $o) (local.get $ws))))
            (local.set $bo (f32.load (i32.add (local.get $b) (i32.shl (local.get $o) (i32.const 2)))))
            (local.set $yo (i32.add (i32.add (local.get $y) (i32.mul (local.get $t) (local.get $ys))) (i32.shl (local.get $o) (i32.const 2))))
            (f32.store (local.get $yo) (f32.add (call $dot (local.get $x0) (local.get $w0) (local.get $nb)) (local.get $bo)))
            (f32.store (i32.add (local.get $yo) (local.get $mb)) (f32.add (call $dot (local.get $x1) (local.get $w0) (local.get $nb)) (local.get $bo)))
            (local.set $o (i32.add (local.get $o) (i32.const 1)))
            (br $rl)))
        (local.set $t (i32.add (local.get $t) (i32.const 2)))
        (br $tl)))
    ;; last row when T is odd
    (if (i32.lt_s (local.get $t) (local.get $T))
      (then
        (local.set $x0 (i32.add (local.get $x) (i32.mul (local.get $t) (local.get $xs))))
        (local.set $o (i32.const 0))
        (block $ldone
          (loop $ll
            (br_if $ldone (i32.ge_s (local.get $o) (local.get $m)))
            (f32.store
              (i32.add (i32.add (local.get $y) (i32.mul (local.get $t) (local.get $ys))) (i32.shl (local.get $o) (i32.const 2)))
              (f32.add (call $dot (local.get $x0) (i32.add (local.get $w) (i32.mul (local.get $o) (local.get $ws))) (local.get $nb))
                       (f32.load (i32.add (local.get $b) (i32.shl (local.get $o) (i32.const 2))))))
            (local.set $o (i32.add (local.get $o) (i32.const 1)))
            (br $ll))))))
  (func (export "mm") (param $x i32) (param $T i32) (param $n4 i32) (param $w i32) (param $b i32) (param $m i32) (param $y i32)
    (call $mms (local.get $x) (i32.shl (local.get $n4) (i32.const 2)) (local.get $T) (local.get $n4)
               (local.get $w) (i32.shl (local.get $n4) (i32.const 2)) (local.get $b) (local.get $m)
               (local.get $y) (i32.shl (local.get $m) (i32.const 2))))

  ;; exp on 4 lanes: x = n ln2 + r, |r| <= ln2/2, degree-6 Taylor for e^r
  ;; (rel. error ~2e-7), 2^n built in the exponent bits. Below -87 gives 0.
  (func $exp4 (param $x v128) (result v128)
    (local $n v128) (local $r v128) (local $p v128) (local $lo v128)
    (local.set $lo (f32x4.lt (local.get $x) (v128.const f32x4 -87 -87 -87 -87)))
    (local.set $x (f32x4.min (f32x4.max (local.get $x) (v128.const f32x4 -87 -87 -87 -87)) (v128.const f32x4 88 88 88 88)))
    (local.set $n (f32x4.nearest (f32x4.mul (local.get $x) (v128.const f32x4 1.442695041 1.442695041 1.442695041 1.442695041))))
    (local.set $r (f32x4.sub (local.get $x) (f32x4.mul (local.get $n) (v128.const f32x4 0.693145752 0.693145752 0.693145752 0.693145752))))
    (local.set $r (f32x4.sub (local.get $r) (f32x4.mul (local.get $n) (v128.const f32x4 1.428606765e-6 1.428606765e-6 1.428606765e-6 1.428606765e-6))))
    (local.set $p (v128.const f32x4 1.388888889e-3 1.388888889e-3 1.388888889e-3 1.388888889e-3))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 8.333333333e-3 8.333333333e-3 8.333333333e-3 8.333333333e-3)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 4.166666667e-2 4.166666667e-2 4.166666667e-2 4.166666667e-2)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 0.1666666667 0.1666666667 0.1666666667 0.1666666667)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 0.5 0.5 0.5 0.5)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 1 1 1 1)))
    (local.set $p (f32x4.add (f32x4.mul (local.get $p) (local.get $r)) (v128.const f32x4 1 1 1 1)))
    (local.set $p (f32x4.mul (local.get $p)
      (i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s (local.get $n)) (v128.const i32x4 127 127 127 127)) (i32.const 23))))
    (v128.andnot (local.get $p) (local.get $lo)))

  (func $exp1 (param $x f32) (result f32)
    (f32x4.extract_lane 0 (call $exp4 (f32x4.splat (local.get $x)))))

  ;; gelu (tanh form, as x / (1 + exp(-2u))) in place on n floats at p
  (func $gelu4 (param $v v128) (result v128)
    (f32x4.div (local.get $v)
      (f32x4.add (v128.const f32x4 1 1 1 1)
        (call $exp4 (f32x4.mul (v128.const f32x4 -1.5957691216 -1.5957691216 -1.5957691216 -1.5957691216)
          (f32x4.add (local.get $v)
            (f32x4.mul (v128.const f32x4 0.044715 0.044715 0.044715 0.044715)
              (f32x4.mul (local.get $v) (f32x4.mul (local.get $v) (local.get $v))))))))))

  (func (export "gelu") (param $p i32) (param $n i32)
    (local $e i32) (local $e4 i32)
    (local.set $e (i32.add (local.get $p) (i32.shl (local.get $n) (i32.const 2))))
    (local.set $e4 (i32.add (local.get $p) (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2))))
    (block $d (loop $l
      (br_if $d (i32.ge_u (local.get $p) (local.get $e4)))
      (v128.store (local.get $p) (call $gelu4 (v128.load (local.get $p))))
      (local.set $p (i32.add (local.get $p) (i32.const 16)))
      (br $l)))
    (block $d (loop $l
      (br_if $d (i32.ge_u (local.get $p) (local.get $e)))
      (f32.store (local.get $p) (f32x4.extract_lane 0 (call $gelu4 (f32x4.splat (f32.load (local.get $p))))))
      (local.set $p (i32.add (local.get $p) (i32.const 4)))
      (br $l))))

  ;; row softmax in place over rows x cols at p, scores scaled by s plus an
  ;; additive mask (0 or -1e9 per column) at mk; rows are rs bytes apart
  (func (export "softmax") (param $p i32) (param $rows i32) (param $cols i32) (param $s f32) (param $mk i32) (param $rs i32)
    (local $r i32) (local $j i32) (local $q i32) (local $c4 i32) (local $v f32) (local $mx f32) (local $z f32) (local $acc v128) (local $m4 v128)
    (local.set $c4 (i32.and (local.get $cols) (i32.const -4)))
    (block $rd (loop $rl
      (br_if $rd (i32.ge_s (local.get $r) (local.get $rows)))
      (local.set $mx (f32.const -inf))
      (local.set $j (i32.const 0))
      (block $d (loop $l
        (br_if $d (i32.ge_s (local.get $j) (local.get $cols)))
        (local.set $q (i32.add (local.get $p) (i32.shl (local.get $j) (i32.const 2))))
        (local.set $v (f32.add (f32.mul (f32.load (local.get $q)) (local.get $s))
                               (f32.load (i32.add (local.get $mk) (i32.shl (local.get $j) (i32.const 2))))))
        (f32.store (local.get $q) (local.get $v))
        (local.set $mx (f32.max (local.get $mx) (local.get $v)))
        (local.set $j (i32.add (local.get $j) (i32.const 1)))
        (br $l)))
      (local.set $m4 (f32x4.splat (local.get $mx)))
      (local.set $acc (v128.const f32x4 0 0 0 0))
      (local.set $j (i32.const 0))
      (block $d (loop $l
        (br_if $d (i32.ge_s (local.get $j) (local.get $c4)))
        (local.set $q (i32.add (local.get $p) (i32.shl (local.get $j) (i32.const 2))))
        (v128.store (local.get $q) (call $exp4 (f32x4.sub (v128.load (local.get $q)) (local.get $m4))))
        (local.set $acc (f32x4.add (local.get $acc) (v128.load (local.get $q))))
        (local.set $j (i32.add (local.get $j) (i32.const 4)))
        (br $l)))
      (local.set $z (call $hsum (local.get $acc)))
      (block $d (loop $l
        (br_if $d (i32.ge_s (local.get $j) (local.get $cols)))
        (local.set $q (i32.add (local.get $p) (i32.shl (local.get $j) (i32.const 2))))
        (local.set $v (call $exp1 (f32.sub (f32.load (local.get $q)) (local.get $mx))))
        (f32.store (local.get $q) (local.get $v))
        (local.set $z (f32.add (local.get $z) (local.get $v)))
        (local.set $j (i32.add (local.get $j) (i32.const 1)))
        (br $l)))
      (local.set $m4 (f32x4.splat (local.get $z)))
      (local.set $j (i32.const 0))
      (block $d (loop $l
        (br_if $d (i32.ge_s (local.get $j) (local.get $c4)))
        (local.set $q (i32.add (local.get $p) (i32.shl (local.get $j) (i32.const 2))))
        (v128.store (local.get $q) (f32x4.div (v128.load (local.get $q)) (local.get $m4)))
        (local.set $j (i32.add (local.get $j) (i32.const 4)))
        (br $l)))
      (block $d (loop $l
        (br_if $d (i32.ge_s (local.get $j) (local.get $cols)))
        (local.set $q (i32.add (local.get $p) (i32.shl (local.get $j) (i32.const 2))))
        (f32.store (local.get $q) (f32.div (f32.load (local.get $q)) (local.get $z)))
        (local.set $j (i32.add (local.get $j) (i32.const 1)))
        (br $l)))
      (local.set $p (i32.add (local.get $p) (local.get $rs)))
      (local.set $r (i32.add (local.get $r) (i32.const 1)))
      (br $rl))))

  ;; layer norm over T rows of d floats (d a multiple of 4), eps 1e-5, x -> y
  (func (export "ln") (param $x i32) (param $T i32) (param $d i32) (param $g i32) (param $b i32) (param $y i32)
    (local $t i32) (local $i i32) (local $db i32) (local $acc v128) (local $mu v128) (local $inv v128) (local $v v128)
    (local.set $db (i32.shl (local.get $d) (i32.const 2)))
    (block $td (loop $tl
      (br_if $td (i32.ge_s (local.get $t) (local.get $T)))
      (local.set $acc (v128.const f32x4 0 0 0 0))
      (local.set $i (i32.const 0))
      (loop $l
        (local.set $acc (f32x4.add (local.get $acc) (v128.load (i32.add (local.get $x) (local.get $i)))))
        (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 16))) (local.get $db))))
      (local.set $mu (f32x4.splat (f32.div (call $hsum (local.get $acc)) (f32.convert_i32_s (local.get $d)))))
      (local.set $acc (v128.const f32x4 0 0 0 0))
      (local.set $i (i32.const 0))
      (loop $l
        (local.set $v (f32x4.sub (v128.load (i32.add (local.get $x) (local.get $i))) (local.get $mu)))
        (local.set $acc (f32x4.add (local.get $acc) (f32x4.mul (local.get $v) (local.get $v))))
        (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 16))) (local.get $db))))
      (local.set $inv (f32x4.splat (f32.div (f32.const 1)
        (f32.sqrt (f32.add (f32.div (call $hsum (local.get $acc)) (f32.convert_i32_s (local.get $d))) (f32.const 1e-5))))))
      (local.set $i (i32.const 0))
      (loop $l
        (v128.store (i32.add (local.get $y) (local.get $i))
          (f32x4.add
            (f32x4.mul (f32x4.mul (f32x4.sub (v128.load (i32.add (local.get $x) (local.get $i))) (local.get $mu)) (local.get $inv))
                       (v128.load (i32.add (local.get $g) (local.get $i))))
            (v128.load (i32.add (local.get $b) (local.get $i)))))
        (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 16))) (local.get $db))))
      (local.set $x (i32.add (local.get $x) (local.get $db)))
      (local.set $y (i32.add (local.get $y) (local.get $db)))
      (local.set $t (i32.add (local.get $t) (i32.const 1)))
      (br $tl))))

  ;; y += x over n floats (n a multiple of 4)
  (func (export "add") (param $y i32) (param $x i32) (param $n i32)
    (local $e i32)
    (local.set $e (i32.add (local.get $y) (i32.shl (local.get $n) (i32.const 2))))
    (block $d (loop $l
      (br_if $d (i32.ge_u (local.get $y) (local.get $e)))
      (v128.store (local.get $y) (f32x4.add (v128.load (local.get $y)) (v128.load (local.get $x))))
      (local.set $y (i32.add (local.get $y) (i32.const 16)))
      (local.set $x (i32.add (local.get $x) (i32.const 16)))
      (br $l))))

  ;; dst[c][r] = src[r][c] for rows x cols floats; ss, ds are row strides in bytes
  (func (export "tr") (param $src i32) (param $ss i32) (param $rows i32) (param $cols i32) (param $dst i32) (param $ds i32)
    (local $r i32) (local $c i32) (local $sp i32)
    (block $rd (loop $rl
      (br_if $rd (i32.ge_s (local.get $r) (local.get $rows)))
      (local.set $sp (i32.add (local.get $src) (i32.mul (local.get $r) (local.get $ss))))
      (local.set $c (i32.const 0))
      (block $cd (loop $cl
        (br_if $cd (i32.ge_s (local.get $c) (local.get $cols)))
        (f32.store (i32.add (i32.add (local.get $dst) (i32.mul (local.get $c) (local.get $ds))) (i32.shl (local.get $r) (i32.const 2)))
                   (f32.load (i32.add (local.get $sp) (i32.shl (local.get $c) (i32.const 2)))))
        (local.set $c (i32.add (local.get $c) (i32.const 1)))
        (br $cl)))
      (local.set $r (i32.add (local.get $r) (i32.const 1)))
      (br $rl))))
)
