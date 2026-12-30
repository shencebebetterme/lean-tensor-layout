import Lean
import TensorLayout

#print axioms TensorLayout.sound
#print axioms TensorLayout.complete
#print axioms TensorLayout.Shape.flat_compatible_iff
#print axioms TensorLayout.Valid.flat_owners_iff
#print axioms TensorLayout.Valid.projection
#print axioms TensorLayout.Balanced.ones
#print axioms TensorLayout.Balanced.count

open Lean in
run_cmd do
  let env ← getEnv
  let mut checked : Nat := 0
  for name in #[`TensorLayout, `TensorLayout.Layout, `TensorLayout.Audit,
      `TensorLayout.Projection, `TensorLayout.Collision] do
    let some i := env.getModuleIdx? name | throwError "Missing module: {name}"
    for ci in env.header.moduleData[i.toNat]!.constants do
      if ci.isAxiom then throwError "Unexpected axiom: {ci.name}"
      if ci.isTheorem then
        for ax in ← collectAxioms ci.name do
          unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
            throwError "{ci.name} relies on {ax}"
        checked := checked + 1
  logInfo m!"Audited {checked} theorems"
