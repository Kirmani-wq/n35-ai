# Luma: current support routing (phase 1)

This increment extends the existing non-clinical understanding, strategy,
intervention, generation and evaluation pipeline. It changes no public API,
database, user-visible navigation or model-call count.

* Understanding may extract a current explicit preference (listen only,
  no advice/exercises/questions, pause) and an optional reflective focus.
  Each signal must carry a quote from the latest user message. Quote matching
  checks provenance, not whether the model interpreted that quote correctly.
* Strategy selection first applies the existing risk, distress, intent and
  pattern rules. For low-risk turns, supported preferences restrict ordinary
  support; listening or pausing can override inferred needs. Declining an
  exercise also blocks offering another structured exercise.
* Low-distress emotional exploration can refine the ordinary reflective
  strategy toward emotional awareness, values, relationships or thoughts.
  The focus cannot independently authorise advice, belief challenging or
  exercises. It does not assign a clinical therapy.
* Intervention selection observes the activity restriction as well as all
  original risk, review and individual-feedback requirements.
* Evaluation checks adherence to preferences and the existing safety policy.
  An otherwise accepted candidate with an obvious question mark after a
  no-question boundary is revised, not accepted. High-risk and uncertain
  safety handling remain in place. Question-mark matching does not detect
  every possible implicit question.
* The existing consent and learning gates are unchanged. New signals are
  turn-local and are not persisted as a new personal profile or used for
  training the underlying LLM. Unsupported signals are excluded from the
  companion generation context.

These are conversational skills, not a delivery engine for clinical therapy.
Trauma processing and specialist protocols are outside the autonomous agent.
Reviewed activity content remains behind the existing production gates.

Validation: synthetic and mocked-agent tests cover focus routing, explicit
boundaries, current-message provenance, safety precedence, review gates,
generation/evaluation handoff and follow-up suppression. They do not establish
clinical effectiveness or real-world LLM reliability.

Next increment: consented onboarding answers and editable wellbeing profile
feeding the same strategy engine. Then link reviewed activity recommendations,
sleep support and meaningful actions to that profile and measured user feedback.
