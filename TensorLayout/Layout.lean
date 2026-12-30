import Std

/-!
The consumer here uses one independently padded CUTLASS SFB layout per batch.
Each 16 consecutive K lanes use one scale. A tile stores 128 rows × 4 scales.
All offsets are zero-based byte offsets into the scale image.
-/
namespace TensorLayout

structure Shape where
  batches : Nat
  rows : Nat
  groups : Nat
  deriving Repr, DecidableEq

structure Cell where
  batch : Nat
  row : Nat
  group : Nat
  deriving Repr, DecidableEq

private theorem combine_lt {a b m n : Nat} (ha : a < m) (hb : b < n) :
    a * n + b < m * n := by
  have h := Nat.mul_le_mul_right n ha
  rw [Nat.succ_mul] at h
  omega

private theorem div_join (a : Nat) {b n : Nat} (hb : b < n) : (a * n + b) / n = a := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]

private theorem mod_join (a : Nat) {b n : Nat} (hb : b < n) : (a * n + b) % n = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

private theorem join_split (a n : Nat) : a / n * n + a % n = a := by
  rw [Nat.mul_comm, Nat.div_add_mod]

namespace Shape

variable (s : Shape)

def rowTiles := (s.rows + 127) / 128
def colTiles := (s.groups + 3) / 4
def paddedRows := s.rowTiles * 128
def paddedGroups := s.colTiles * 4
def size := s.batches * s.rowTiles * s.colTiles * 512
def liveCount := s.batches * s.rows * s.groups

def live (p : Cell) : Prop := p.batch < s.batches ∧ p.row < s.rows ∧ p.group < s.groups
def covers (p : Cell) : Prop :=
  p.batch < s.batches ∧ p.row < s.paddedRows ∧ p.group < s.paddedGroups

instance (p : Cell) : Decidable (s.live p) := by unfold live; infer_instance
instance (p : Cell) : Decidable (s.covers p) := by unfold covers; infer_instance

theorem covers_live {p : Cell} (h : s.live p) : s.covers p := by
  unfold covers paddedRows paddedGroups rowTiles colTiles
  unfold live at h
  omega

def src (p : Cell) := (p.batch * s.rows + p.row) * s.groups + p.group

def query (p : Cell) := (p.batch * s.paddedRows + p.row) * s.paddedGroups + p.group

theorem src_lt {p : Cell} (h : s.live p) : s.src p < s.liveCount :=
  combine_lt (combine_lt h.1 h.2.1) h.2.2

def liveAt (i : Nat) : Cell :=
  ⟨i / s.groups / s.rows, i / s.groups % s.rows, i % s.groups⟩

theorem liveAt_live {i : Nat} (hi : i < s.liveCount) : s.live (s.liveAt i) := by
  have hg : 0 < s.groups := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) hi)
  have htop : i / s.groups < s.batches * s.rows :=
    (Nat.div_lt_iff_lt_mul hg).mpr hi
  have hr : 0 < s.rows := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) htop)
  exact ⟨(Nat.div_lt_iff_lt_mul hr).mpr htop, Nat.mod_lt _ hr, Nat.mod_lt _ hg⟩

theorem liveAt_src {p : Cell} (hp : s.live p) : s.liveAt (s.src p) = p := by
  simp only [src, liveAt, div_join _ hp.2.2, mod_join _ hp.2.2, div_join _ hp.2.1,
    mod_join _ hp.2.1]

theorem src_injective {p q : Cell} (hp : s.live p) (hq : s.live q)
    (he : s.src p = s.src q) : p = q := by
  have e := congrArg s.liveAt he
  rwa [s.liveAt_src hp, s.liveAt_src hq] at e

theorem query_lt {p : Cell} (h : s.covers p) : s.query p < s.size := by
  have he : s.size = s.batches * s.paddedRows * s.paddedGroups := by
    unfold size paddedRows paddedGroups
    rw [show 512 = 128 * 4 from rfl]
    ac_rfl
  rw [he]
  exact combine_lt (combine_lt h.1 h.2.1) h.2.2

/-- A row's low five bits select the line. The next two select its four-byte word. -/
def inner (r g : Nat) := r % 128 % 32 * 16 + r % 128 / 32 * 4 + g % 4

def innerRow (a : Nat) := a / 16 + a % 16 / 4 * 32

theorem inner_lt (r g : Nat) : inner r g < 512 := by unfold inner; omega

theorem inner_row (r g : Nat) : innerRow (inner r g) = r % 128 := by
  unfold innerRow inner
  omega

theorem inner_col (r g : Nat) : inner r g % 4 = g % 4 := by unfold inner; omega

/-- Tiling order from fastest to slowest outside a 512-byte tile is K, N, L. -/
def slot (p : Cell) :=
  ((p.batch * s.rowTiles + p.row / 128) * s.colTiles + p.group / 4) * 512 +
    inner p.row p.group

def unslot (a : Nat) : Cell :=
  let tile := a / 512
  let br := tile / s.colTiles
  ⟨br / s.rowTiles, br % s.rowTiles * 128 + innerRow (a % 512),
    tile % s.colTiles * 4 + (a % 512) % 4⟩

theorem slot_lt {p : Cell} (h : s.covers p) : s.slot p < s.size :=
  combine_lt (combine_lt (combine_lt h.1 ((Nat.div_lt_iff_lt_mul (by decide : 0 < 128)).mpr h.2.1))
    ((Nat.div_lt_iff_lt_mul (by decide : 0 < 4)).mpr h.2.2)) (inner_lt ..)

theorem unslot_slot {p : Cell} (h : s.covers p) : s.unslot (s.slot p) = p := by
  have hr : p.row / 128 < s.rowTiles := (Nat.div_lt_iff_lt_mul (by decide)).mpr h.2.1
  have hg : p.group / 4 < s.colTiles := (Nat.div_lt_iff_lt_mul (by decide)).mpr h.2.2
  simp only [slot, unslot, div_join _ (inner_lt ..), mod_join _ (inner_lt ..), div_join _ hg,
    mod_join _ hg, div_join _ hr, mod_join _ hr, inner_row, inner_col, join_split]

theorem slot_injective {p q : Cell} (hp : s.covers p) (hq : s.covers q)
    (h : s.slot p = s.slot q) : p = q := by
  have e := congrArg s.unslot h
  rwa [s.unslot_slot hp, s.unslot_slot hq] at e

theorem unslot_covers {a : Nat} (ha : a < s.size) : s.covers (s.unslot a) := by
  have h₁ : a / 512 < s.batches * s.rowTiles * s.colTiles :=
    (Nat.div_lt_iff_lt_mul (by decide)).mpr ha
  have hc : 0 < s.colTiles := Nat.pos_of_mul_pos_left (by omega : 0 < s.batches * s.rowTiles * s.colTiles)
  have h₂ : a / 512 / s.colTiles < s.batches * s.rowTiles :=
    (Nat.div_lt_iff_lt_mul hc).mpr h₁
  have hr : 0 < s.rowTiles := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) h₂)
  exact ⟨(Nat.div_lt_iff_lt_mul hr).mpr h₂,
    combine_lt (Nat.mod_lt _ hr) (by unfold innerRow; omega : innerRow (a % 512) < 128),
    combine_lt (Nat.mod_lt _ hc) (Nat.mod_lt _ (by decide : 0 < 4))⟩

theorem slot_unslot (a : Nat) : s.slot (s.unslot a) = a := by
  have hr : innerRow (a % 512) < 128 := by unfold innerRow; omega
  have innerEq (r g : Nat) :
      inner (r * 128 + innerRow (a % 512)) (g * 4 + a % 512 % 4) = a % 512 := by
    unfold inner
    rw [mod_join _ hr, mod_join _ (Nat.mod_lt _ (by decide : 0 < 4))]
    unfold innerRow
    omega
  simp only [unslot, slot, div_join _ hr, div_join _ (Nat.mod_lt _ (by decide : 0 < 4)),
    innerEq, join_split]

/-- Each physical byte has one logical owner, including the padding positions. -/
theorem owner_unique {a : Nat} (ha : a < s.size) :
    ∃ p, s.covers p ∧ s.slot p = a ∧ ∀ q, s.covers q → s.slot q = a → q = p :=
  ⟨s.unslot a, s.unslot_covers ha, s.slot_unslot a, fun _ hq e =>
    s.slot_injective hq (s.unslot_covers ha) (e.trans (s.slot_unslot a).symm)⟩

/-- Flatten L and N before calling the two-dimensional swizzle. -/
def flatSlot (p : Cell) :=
  let r := p.batch * s.rows + p.row
  (r / 128 * s.colTiles + p.group / 4) * 512 + inner r p.group

def flatRowTiles := (s.batches * s.rows + 127) / 128
def flatSize := s.flatRowTiles * s.colTiles * 512

/-- The per-batch padding saved by flattening can be less than one tile.
In that case even the exact allocation sizes fail to distinguish the layouts. -/
theorem same_size_iff (hg : 0 < s.groups) :
    s.flatSize = s.size ↔ s.batches * (s.paddedRows - s.rows) < 128 := by
  have hc : 0 < s.colTiles := by unfold colTiles; omega
  unfold flatSize size
  rw [Nat.mul_left_inj (by decide : 512 ≠ 0), Nat.mul_left_inj (Nat.ne_of_gt hc), Nat.mul_sub]
  have hle : s.batches * s.rows ≤ s.batches * s.paddedRows :=
    Nat.mul_le_mul_left _ (by unfold paddedRows rowTiles; omega)
  unfold paddedRows at *
  rw [← Nat.mul_assoc] at hle ⊢
  unfold flatRowTiles
  omega

/-- The first scale of batch 1 is already displaced for any unaligned row count. -/
theorem boundary_shift (hg : 0 < s.groups) (hu : s.rows % 128 ≠ 0) :
    s.flatSlot ⟨1, 0, 0⟩ < s.slot ⟨1, 0, 0⟩ := by
  have hc : 0 < s.colTiles := by unfold colTiles; omega
  have h : s.rows / 128 < s.rowTiles := by unfold rowTiles; omega
  have hm := Nat.mul_lt_mul_of_pos_right h hc
  have hi := inner_lt s.rows 0
  simp only [flatSlot, slot, Nat.one_mul, Nat.add_zero, Nat.zero_div]
  omega

/-- For positive dimensions, the geometry alone decides when flat batching
preserves the scale owner of every live group for all possible inputs. -/
theorem flat_compatible_iff (hb : 0 < s.batches) (hr : 0 < s.rows) (hg : 0 < s.groups) :
    (∀ p, s.live p → s.flatSlot p = s.slot p) ↔
      s.batches = 1 ∨ s.rows % 128 = 0 := by
  constructor
  · intro h
    by_cases hs : s.batches = 1
    · exact .inl hs
    by_cases hu : s.rows % 128 = 0
    · exact .inr hu
    have e := h ⟨1, 0, 0⟩ ⟨by dsimp; omega, hr, hg⟩
    exact False.elim (Nat.ne_of_lt (s.boundary_shift hg hu) e)
  · intro h p hp
    have e : p.batch * s.rows + p.row = p.row + p.batch * s.rowTiles * 128 := by
      rcases h with hb1 | hm
      · have hz : p.batch = 0 := by have := hp.1; omega
        simp [hz]
      · have he : s.rows = s.rowTiles * 128 := by unfold rowTiles; omega
        rw [he, Nat.mul_assoc, Nat.add_comm]
    simp only [flatSlot, slot, e, Nat.add_mul_div_right _ _ (by decide : 0 < 128),
      inner, Nat.add_mul_mod_self_right]
    rw [Nat.add_comm (p.row / 128) _]

end Shape
end TensorLayout
