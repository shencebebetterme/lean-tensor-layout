import TensorLayout.Collision

namespace TensorLayout

/-- A check of logical coordinates suffices for a contract over the complete
physical image, since each byte has a unique inverse in the padded domain. -/
theorem sound {t : Trace} (h : check t = true) : Valid t := by
  obtain ⟨fits, tests⟩ := (check_iff_test t).mp h
  have all := fun p hp => (t.test_iff p).mp (tests p hp)
  refine ⟨fits, fun p hp => (all p hp).1, fun a ha => ?_⟩
  obtain ⟨read, rest⟩ := all _ (t.shape.unslot_covers ha)
  rwa [read, t.shape.slot_unslot] at rest

end TensorLayout
