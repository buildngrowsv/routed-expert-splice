# A seven-coordinate donor edit changed exact loop outputs in frozen Qwen2.5-72B

We supplied a value from a frozen Qwen2.5-Coder-7B donor to a frozen Qwen2.5-72B recipient through a seven-coordinate residual edit. The recipient produced both exact counterfactual loop outputs while preserving an independent audit value in 359 of 501 native-qualified pairs. Wrong-value and norm-matched orthogonal controls solved zero pairs. A dense linear stitch solved 353 pairs, with no clear difference from the narrow edit. In a complementary stored-fact task, a learned map into frozen Qwen2.5-7B transferred facts about held-out people, while a text relay remained substantially stronger. Together these tests bound what the two frozen models can do with the transferred state in this setting.

## Exact operand transfer with an untouched audit value

The donor sees a program that returns an operand directly. The recipient sees a Python accumulator loop with a different starting operand. At the recipient's assignment site, we add the mapped difference between donor states for the two values. The seven-coordinate interface, injection site and gain were fixed using earlier direct-return cases. The held-out loop uses new seeds and changes the computation after the intervention site. Each pair tests both swap directions. A pass requires every output token in both tuples to match the unique greedy maximum, including the second field, which should retain its original value.

The native screen admitted 43 of 64 loop pairs and zero of 64 conditional pairs. The original two-family protocol stopped there. The separately registered loop comparison used 768 new pairs. Of those, 501 qualified because the unedited recipient solved both native versions. The unrelated second field and the paired swaps distinguish selective value transfer from changing a single output token. [Protocol and pinned checkpoints](../FLAGSHIP.md) · [Native screen evidence](qualification)

| Intervention | Native-qualified pairs, out of 501 | All pairs, out of 768 |
|---|---:|---:|
| Seven-coordinate donor edit | 359 | 430 |
| Dense affine stitch fitted on the same direct-return contrasts | 353 | 427 |
| Whole recipient activation exchange at the same site | 367 | 429 |
| Wrong donor value | 0 | 0 |
| Norm-matched orthogonal edit | 0 | 0 |

The narrow edit reached 71.7% on the native-qualified pairs. Its advantage over the dense stitch was +1.20 percentage points, with a paired bootstrap 95% interval from −1.60 to +3.99 points. Whole-state exchange cleared the registered 70% positive-control floor. This tests selective value use on these loop templates with related checkpoints. The conditional intervention, cross-family transfer and any practical advantage over transmitting the operand as text remain untested in this benchmark. [Pair-level traces and source receipt](held-out-loop)

## Stored-fact transfer and a direct text comparison

We fine-tuned a Qwen2.5-0.5B donor on randomly assigned fictional biographies. Both models stayed frozen during map fitting. We trained the map on questions about 2,000 people and scored separate question phrasings for 2,000 different people. The stored-fact metric is closed-set first-token accuracy. Earlier text generation by the donor is allowed in the text-relay arm.

| Condition | Direct questions, out of 20,000 | Country questions, out of 6,000 |
|---|---:|---:|
| Best rank-256 map into frozen 7B | 11,604 | 1,247 |
| Donor alone | 19,715 | 597 |
| Frozen recipient alone | 775 | 269 |
| Donor answer relayed in text | 19,472 | 1,386 |
| Host LoRA on the map-training people | 702 | 691 |
| Untrained donor, rank-64 map | 774 | 501 |

The best map recovered 58.86% of the donor’s direct accuracy, below the registered 60% threshold. It averaged 55.30% accuracy across three seeds, and the layer and rank were chosen on the reported evaluation panel. Giving it the trained donor's state for a different person reduced reported direct accuracy to 3.75%, near the 3.73% chance level. The wrong-person measurement survives as a run summary. A separate shuffled-fact donor reached only 17.6% direct accuracy before its cap, making its chance-level map result weak evidence for that control.

On the separate 1,000-person scale panel, the 14B and 32B recipients scored 58.97% and 56.27% on direct questions. The 72B stored-fact attempt was killed before reporting a training step, and the result remains unresolved at that size. The 72B loop results above come from a separate completed intervention. [Stored-fact scores and receipts](knowledge-scores.tar.gz) · [Registered protocol and source](knowledge-source.zip)

## Relation to earlier work

Affine model stitching already transfers residual-stream features and steering vectors across models. CALM composes frozen models using learned cross-attention. XBridge and POND report communication across model families and compare against text methods. This study measures the effect of a targeted operand edit on complete paired outputs with an independently preserved field. Its complementary stored-fact experiment gives a direct relay comparison and shows where the hidden-state route fell short. [Chen et al., NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/4569a868e7aa891248832ec08445d071-Abstract-Conference.html) · [CALM](https://arxiv.org/abs/2401.02412) · [XBridge](https://arxiv.org/abs/2608.11676) · [POND](https://arxiv.org/abs/2611.21301)

## Verification

Run the [loop verifier](verify_loop.py) with the [pinned Qwen2.5-72B tokenizer](https://huggingface.co/Qwen/Qwen2.5-72B/blob/efba10c8e54e91e0d9570ab5f7b51a958474d4cb/tokenizer.json). It reconstructs the correct tuples, checks all token-level traces and recomputes the paired intervals. Extract the [stored-fact archive](knowledge-scores.tar.gz) to an empty directory and pass that directory to the [stored-fact verifier](verify_knowledge.py). Absolute Studio path prefixes were removed from the stored-fact JSON summaries. The per-question score files are byte-identical to the execution artifacts. [Original stored-fact audit](knowledge-7b-audit.json)
