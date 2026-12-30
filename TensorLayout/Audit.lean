import TensorLayout.Layout

/-!
Each captured buffer is a little-endian integer with a width fixed by the shape.
Zero high bytes count towards that width. Inputs carry a producer's tagged swizzle
and a consumer's actual SFB addresses independently of the scale values.
-/
namespace TensorLayout

structure Trace where
  shape : Shape
  source : Nat
  packed : Nat
  owners : Nat
  offsets : Nat
  qdata : Nat
  deriving Repr, DecidableEq

def byte (n i : Nat) : Nat := (n >>> (8 * i)) % 256
def word16 (n i : Nat) : Nat := (n >>> (16 * i)) % 65536

namespace Trace
variable (t : Trace)

def addr (p : Cell) : Nat := word16 t.offsets (t.shape.query p)
def owner (a : Nat) : Nat := word16 t.owners a
def scale (a : Nat) : Nat := byte t.packed a
def original (p : Cell) : Nat := byte t.source (t.shape.src p)

def tag (p : Cell) : Nat :=
  if p.row < t.shape.rows ∧ p.group < t.shape.groups then t.shape.src p + 1 else 0

def expected (p : Cell) : Nat :=
  if p.row < t.shape.rows ∧ p.group < t.shape.groups then t.original p else 0

/-- A nonempty image and exactly sized word fields. The JSON adapter also
checks that physically supplied high zero bytes are present. -/
def fits : Prop :=
  0 < t.shape.batches ∧ 0 < t.shape.rows ∧ 0 < t.shape.groups ∧
  t.shape.size < 65536 ∧
  t.source >>> (8 * t.shape.liveCount) = 0 ∧
  t.packed >>> (8 * t.shape.size) = 0 ∧
  t.owners >>> (16 * t.shape.size) = 0 ∧
  t.offsets >>> (16 * t.shape.size) = 0 ∧
  t.qdata >>> (64 * t.shape.liveCount) = 0

instance : Decidable t.fits := by unfold fits; infer_instance

/-- Local executable check. Query the consumer's address, then inspect the
producer's tag and physical byte there. Codes 0..126 are finite unsigned E4M3. -/
def test (p : Cell) : Bool :=
  let a := t.addr p
  a == t.shape.slot p && t.owner a == t.tag p &&
    t.scale a == t.expected p && t.scale a < 127

theorem test_iff (p : Cell) :
    t.test p = true ↔ t.addr p = t.shape.slot p ∧
      t.owner (t.addr p) = t.tag p ∧ t.scale (t.addr p) = t.expected p ∧
      t.scale (t.addr p) < 127 := by
  simp only [test, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, and_assoc]

end Trace

/-- Semantic contract. Covers all consumer queries and, independently, every
physical byte, including bytes in the gaps around K and between batches. -/
def Valid (t : Trace) : Prop :=
  t.fits ∧
  (∀ p, t.shape.covers p → t.addr p = t.shape.slot p) ∧
  (∀ a, a < t.shape.size →
    t.owner a = t.tag (t.shape.unslot a) ∧
    t.scale a = t.expected (t.shape.unslot a) ∧ t.scale a < 127)

def allBelow (f : Nat → Bool) : Nat → Bool
  | 0 => true
  | n + 1 => f n && allBelow f n

theorem allBelow_iff (f : Nat → Bool) (n : Nat) :
    allBelow f n = true ↔ ∀ i, i < n → f i = true := by
  induction n with
  | zero => simp [allBelow]
  | succ n ih =>
    rw [allBelow, Bool.and_eq_true, ih]
    constructor
    · intro h i hi
      by_cases he : i = n
      · exact he.symm ▸ h.1
      · exact h.2 _ (by omega)
    · intro h
      exact ⟨h n (by omega), fun i hi => h i (by omega)⟩

def check (t : Trace) : Bool :=
  decide t.fits && allBelow (fun b =>
    allBelow (fun r =>
      allBelow (fun g => t.test ⟨b, r, g⟩) t.shape.paddedGroups)
      t.shape.paddedRows) t.shape.batches

theorem check_iff_test (t : Trace) :
    check t = true ↔ t.fits ∧ ∀ p, t.shape.covers p → t.test p = true := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, allBelow_iff]
  constructor
  · intro h
    exact ⟨h.1, fun p hp => h.2 p.batch hp.1 p.row hp.2.1 p.group hp.2.2⟩
  · intro h
    exact ⟨h.1, fun b hb r hr g hg => h.2 ⟨b,r,g⟩ ⟨hb,hr,hg⟩⟩

theorem complete {t : Trace} (h : Valid t) : check t = true := by
  apply (check_iff_test t).mpr
  refine ⟨h.1, fun p hp => (t.test_iff p).mpr ⟨h.2.1 p hp, ?_⟩⟩
  have phys := h.2.2 _ (t.shape.slot_lt hp)
  rw [t.shape.unslot_slot hp] at phys
  rw [h.2.1 p hp]
  exact phys

namespace Valid
variable {t : Trace}

/-- The assumptions are just the accepted trace and a live coordinate. -/
theorem read (h : Valid t) {p : Cell} (hp : t.shape.live p) :
    t.addr p < t.shape.size ∧ t.owner (t.addr p) = t.shape.src p + 1 ∧
    t.scale (t.addr p) = t.original p ∧ t.original p < 127 := by
  have hc := t.shape.covers_live hp
  rw [h.2.1 p hc]
  have ha := t.shape.slot_lt hc
  have e := h.2.2 _ ha
  simp only [t.shape.unslot_slot hc, Trace.tag, Trace.expected, ite_eq_left hp.2] at e
  exact ⟨ha, e.1, e.2.1, e.2.1 ▸ e.2.2⟩

theorem padding (h : Valid t) {p : Cell} (hc : t.shape.covers p) (hp : ¬t.shape.live p) :
    t.owner (t.addr p) = 0 ∧ t.scale (t.addr p) = 0 := by
  have dead : ¬(p.row < t.shape.rows ∧ p.group < t.shape.groups) := fun e => hp ⟨hc.1,e⟩
  have e := (t.test_iff _).mp (((check_iff_test t).mp (complete h)).2 _ hc)
  simp only [Trace.tag, Trace.expected, ite_eq_right dead] at e
  exact ⟨e.2.1, e.2.2.1⟩

theorem no_alias (h : Valid t) {p q : Cell} (hp : t.shape.covers p) (hq : t.shape.covers q)
    (same : t.addr p = t.addr q) : p = q := by
  rw [h.2.1 p hp, h.2.1 q hq] at same
  exact t.shape.slot_injective hp hq same

end Valid

/-- Independent of payload values. All input labels appear where a flat
two-dimensional producer would have sent them. Extra occurrences are ignored
in this predicate and ruled out by Valid. -/
def FlatOwners (t : Trace) : Prop :=
  ∀ p, t.shape.live p → t.shape.flatSlot p < t.shape.size ∧
    t.owner (t.shape.flatSlot p) = t.shape.src p + 1

def flatCheck (t : Trace) : Bool :=
  allBelow (fun i =>
    let a := t.shape.flatSlot (t.shape.liveAt i)
    a < t.shape.size && t.owner a == i + 1) t.shape.liveCount

theorem flat_iff (t : Trace) : flatCheck t = true ↔ FlatOwners t := by
  simp only [flatCheck, allBelow_iff, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  constructor
  · intro h p hp
    have here := h _ (t.shape.src_lt hp)
    rwa [t.shape.liveAt_src hp] at here
  · intro h i hi
    have hcell := h _ (t.shape.liveAt_live hi)
    have he : t.shape.src (t.shape.liveAt i) = i := by
      simp only [Shape.src, Shape.liveAt, Nat.mul_comm _ t.shape.rows, Nat.mul_comm _ t.shape.groups,
        Nat.div_add_mod]
    rwa [he] at hcell

/-- In an accepted capture, even a tag for a repeated or zero value has one
location. Neither padding nor another live group can claim the same tag. -/
theorem Valid.tag_address {t : Trace} (h : Valid t) {p : Cell} (hp : t.shape.live p)
    {a : Nat} (ha : a < t.shape.size) (tag : t.owner a = t.shape.src p + 1) :
    a = t.shape.slot p := by
  have eq := (h.2.2 a ha).1.symm.trans tag
  have hc := t.shape.unslot_covers ha
  by_cases hl : t.shape.live (t.shape.unslot a)
  · rw [Trace.tag, ite_eq_left hl.2] at eq
    have same := t.shape.src_injective hl hp (Nat.add_right_cancel eq)
    rw [← same, t.shape.slot_unslot]
  · have dead : ¬((t.shape.unslot a).row < t.shape.rows ∧
        (t.shape.unslot a).group < t.shape.groups) := fun hx => hl ⟨hc.1,hx⟩
    rw [Trace.tag, ite_eq_right dead] at eq
    omega

/-- The geometry test is necessary even when values are duplicated:
a flat producer with traceable tags cannot pass the batch ABI otherwise. -/
theorem Valid.flat_owners_iff {t : Trace} (h : Valid t) :
    FlatOwners t ↔ t.shape.batches = 1 ∨ t.shape.rows % 128 = 0 := by
  rw [← t.shape.flat_compatible_iff h.1.1 h.1.2.1 h.1.2.2.1]
  constructor
  · intro flat p hp
    exact h.tag_address hp (flat p hp).1 (flat p hp).2
  · intro ha p hp
    rw [ha p hp, ← h.2.1 _ (t.shape.covers_live hp)]
    exact ⟨(h.read hp).1, (h.read hp).2.1⟩

end TensorLayout
