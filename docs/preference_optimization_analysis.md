# Preference Optimization Approaches for DETR

## Background: The Core Challenge

DETR's standard training uses:
1. **Hungarian matching**: Bipartite assignment between N predictions and M ground truth boxes
2. **Multi-component loss**: CrossEntropy (class) + L1 (bbox coords) + GIoU (localization)
3. **Full supervision**: Requires exact bounding box coordinates + class labels

Our goal: Replace or augment this with **binary preference signals** ("this prediction is good/bad").

The fundamental tension: Standard DETR loss needs to know *which* GT box a prediction should match and *what* the target coordinates are. Binary feedback only tells us *whether* a prediction is acceptable.

---

## Approach 2: Reward-Weighted Gradients

### Concept
Use Oracle feedback to weight the contribution of each prediction to the loss. Good predictions get reinforced, bad predictions get suppressed or ignored.

### Implementation Plan
```python
def preference_weighted_loss(model, images, gt_boxes, gt_classes, gt_mask, oracle):
    # Forward pass
    class_logits, bbox_preds = model(images)
    class_logits = class_logits[:, -1, :]
    bbox_preds = bbox_preds[:, -1, :].sigmoid()

    pred_classes = class_logits.argmax(dim=-1)

    # Get Oracle feedback for each prediction
    feedback = oracle.get_per_object_feedback(
        bbox_preds, pred_classes, gt_boxes, gt_classes, gt_mask
    )

    # Option A: Only backprop through "good" predictions
    # - Compute standard DETR loss but mask out bad predictions
    # - Problem: Doesn't teach model to avoid bad predictions

    # Option B: Reward-weighted regression
    # For good predictions: minimize distance to matched GT
    # For bad predictions: ??? (no target to regress to)

    # Option C: Soft reward weighting
    # Weight each query's loss contribution by its "goodness"
    # Requires some notion of target for all queries
```

### Key Problem
**For bad predictions, what's the target?**
- We can say "this box is wrong" but not "here's the correct box"
- Without a regression target, we can't compute L1/GIoU loss
- We could push bad predictions toward the "no object" class, but this doesn't help with localization

### Possible Solutions
1. **Classification-only for bad predictions**: Bad → push toward empty class
2. **Matched bad predictions**: If a bad prediction has IoU > 0 with some GT, push it toward that GT (even though it didn't pass threshold)
3. **Contrastive within matched pairs**: Push bad predictions away from their nearest GT

### Verdict
**Partially feasible** but awkward. The asymmetry between good (has target) and bad (no target) makes this messy. Classification can be trained, but localization signal is weak for bad predictions.

---

## Approach 3: Contrastive Learning on Query Embeddings

### Concept
Learn an embedding space where "good" query outputs are distinguishable from "bad" ones. Use this to guide the model toward producing good outputs.

### Implementation Plan
```python
def contrastive_preference_loss(model, images, gt_boxes, gt_classes, gt_mask, oracle):
    # Forward pass - but we need access to intermediate query embeddings
    # Current DETR: queries -> decoder -> linear_class, linear_bbox
    # We need: queries -> decoder -> query_embeddings -> heads

    class_logits, bbox_preds, query_embeddings = model.forward_with_embeddings(images)
    # query_embeddings: (B, N_queries, d_model)

    # Get Oracle feedback
    pred_classes = class_logits[:, -1, :].argmax(dim=-1)
    bbox_preds_final = bbox_preds[:, -1, :].sigmoid()

    feedback = oracle.batch_per_object_feedback(
        bbox_preds_final, pred_classes, gt_boxes, gt_classes, gt_mask
    )

    # Contrastive loss options:

    # Option A: InfoNCE-style
    # - Good queries should be similar to each other
    # - Bad queries should be dissimilar from good queries
    # Problem: What does "similar" mean? Good queries detect different objects

    # Option B: Binary classification head on embeddings
    # - Train auxiliary head: embedding -> P(good)
    # - Use this as reward signal
    # Problem: This IS approach 1 (adding a filtering model)

    # Option C: Prototype-based
    # - Learn prototypes for "good detection" vs "bad detection"
    # - Push embeddings toward/away from prototypes
    # Problem: A good detection of a rectangle ≠ good detection of a circle

    # Option D: Triplet loss with matched GT
    # - Anchor: query embedding
    # - Positive: embedding of matched GT (if good)
    # - Negative: embedding of unmatched GT or other bad query
    # Problem: Need to embed GT boxes somehow
```

### Key Problem
**What makes a "good" embedding?**
- Good detections of different objects should have different embeddings (for classification)
- But we want to learn that they're all "good" in some sense
- This conflates the detection task with the preference task

### Possible Solutions
1. **Separate "quality" embedding**: Add a projection head that maps query embeddings to a quality-aware space, orthogonal to the class-aware space
2. **Use the classification confidence as proxy**: High-confidence correct predictions → good embedding (but this is circular)

### Verdict
**Theoretically interesting but unclear benefit**. The contrastive objective doesn't naturally fit the detection task. We'd be learning "what makes a detection good" in an abstract sense, but it's not clear how this improves bbox regression.

---

## Approach 4: Policy Gradient (REINFORCE-style)

### Concept
Treat DETR as a policy that outputs a set of detections. Use the Oracle's binary feedback as reward. Apply policy gradient to maximize expected reward.

### Implementation Plan
```python
def policy_gradient_loss(model, images, gt_boxes, gt_classes, gt_mask, oracle):
    # Forward pass
    class_logits, bbox_preds = model(images)
    class_logits = class_logits[:, -1, :]  # (B, N, num_classes)
    bbox_preds = bbox_preds[:, -1, :].sigmoid()  # (B, N, 4)

    # Sample discrete actions (class predictions)
    class_probs = F.softmax(class_logits, dim=-1)
    class_dist = Categorical(class_probs)
    sampled_classes = class_dist.sample()  # (B, N)

    # For bbox: treat as continuous action, use reparameterization or score function
    # Option A: Treat bbox_preds as mean of Gaussian, sample around it
    # Option B: Use bbox_preds directly as deterministic policy

    # Get reward from Oracle
    rewards = []
    for i in range(batch_size):
        feedback = oracle.get_per_object_feedback(
            bbox_preds[i], sampled_classes[i], gt_boxes[i], gt_classes[i], gt_mask[i]
        )
        # Reward: +1 for good, -1 for bad (or 0)
        reward = feedback.is_good.float() * 2 - 1  # (N,)
        rewards.append(reward)
    rewards = torch.stack(rewards)  # (B, N)

    # Policy gradient loss
    # L = -E[reward * log π(action|state)]

    # For classification (discrete):
    log_probs_class = class_dist.log_prob(sampled_classes)  # (B, N)
    pg_loss_class = -(rewards * log_probs_class).mean()

    # For bbox (continuous): need score function or reparameterization
    # If treating as Gaussian with fixed variance:
    # log p(bbox | mean=pred) ∝ -||bbox - pred||^2
    # But we don't sample bbox, we use the deterministic pred...

    # Alternative: Just apply reward to the "action" of predicting this bbox
    # This is like saying: if this bbox got good reward, reinforce it
    # Questionable theoretically but might work empirically
```

### Key Problems

1. **Credit assignment**: Each image has ~100 queries. Only a few are "good". How do we know which part of the model to credit?

2. **High variance**: REINFORCE has notoriously high variance. With sparse rewards (most predictions are bad for untrained model), learning will be slow/unstable.

3. **Continuous actions**: Bounding boxes are continuous. Standard policy gradient for continuous actions requires either:
   - Reparameterization (needs differentiable reward - we don't have this)
   - Score function estimator (very high variance for 4D continuous output)

4. **No baseline**: We'd need a value function baseline to reduce variance, which is another model to train.

### Possible Solutions
1. **Per-query baseline**: Subtract mean reward across queries in same image
2. **Entropy regularization**: Encourage exploration to avoid collapse
3. **PPO-style clipping**: Prevent too-large policy updates
4. **Focus on classification only**: Treat bbox as fixed, only RL the class predictions

### Verdict
**Feasible but likely high-variance and slow**. This is the most principled RL approach but inherits all the challenges of RL. Would need careful engineering (baseline, variance reduction, etc.) to work.

---

## New Approach 5: Oracle-Guided Hungarian Matching (Hybrid)

### Concept
Keep the structure of DETR training but use Oracle feedback to *modify* the matching and loss computation.

### Implementation Plan
```python
def oracle_guided_loss(model, images, gt_boxes, gt_classes, gt_mask, oracle):
    # Standard forward pass
    class_logits, bbox_preds = model(images)
    class_logits = class_logits[:, -1, :]
    bbox_preds = bbox_preds[:, -1, :].sigmoid()

    pred_classes = class_logits.argmax(dim=-1)

    # Get Oracle feedback
    feedback = oracle.get_per_object_feedback(
        bbox_preds, pred_classes, gt_boxes, gt_classes, gt_mask
    )

    # Key insight: Oracle tells us which predictions are good matches
    # This IS a matching! Oracle's matched_gt_idx gives us the assignment

    good_preds = feedback.is_good  # (N,) boolean
    matched_gt = feedback.matched_gt_idx  # (N,) indices or -1

    # For good predictions: compute standard loss against matched GT
    # - Classification: cross-entropy toward matched GT class
    # - BBox: L1 + GIoU toward matched GT box

    # For unmatched predictions (predicted non-empty but no good GT match):
    # - Push toward "no object" class
    # - No bbox loss (or small penalty for predicting far from any GT)

    # For missed GT (GT objects with no good prediction):
    # - Standard DETR doesn't explicitly handle this
    # - We could add a "coverage" term but we don't know which query should cover it

    # This is similar to standard DETR but:
    # 1. Matching comes from Oracle (IoU threshold) not Hungarian
    # 2. We know which predictions are "good enough" vs need improvement
```

### Key Insight
The Oracle's per-object feedback is essentially an alternative matching algorithm:
- Hungarian: optimal bipartite matching minimizing cost
- Oracle: threshold-based matching (IoU > 0.5 AND class match)

We can use the Oracle matching directly as supervision signal!

### Advantages
- Leverages existing DETR loss structure
- Clear targets for good predictions
- Natural handling of bad predictions (push to "no object")
- Differentiable end-to-end

### Disadvantages
- Requires GT boxes to compute Oracle feedback (so this is semi-supervised, not pure preference)
- Wait... this uses GT boxes. Is this cheating?

### Clarification
Actually, this approach still requires GT boxes to compute the Oracle feedback. The question is: **what information does the Oracle have access to?**

If Oracle sees: predictions + GT → binary feedback
Then we're using GT boxes indirectly through the Oracle.

The research question becomes: is learning from binary "good/bad" feedback more sample-efficient than learning from full box regression targets?

### Verdict
**Most practical and likely to work**. This preserves differentiability and uses the DETR loss structure. The "preference" aspect is that we use threshold-based matching instead of Hungarian, and we only get binary feedback (not the actual GT boxes for loss computation... wait, we do need GT boxes for the loss).

---

## New Approach 6: Pure Preference Learning (No GT at Inference Time)

### Concept
The model should learn from binary feedback WITHOUT having access to GT boxes during training. This is the true "preference learning" setting.

### The Challenge
Without GT boxes:
- We can't compute L1 loss (no target coordinates)
- We can't compute GIoU loss (no target box)
- We can only compute classification-like losses

### Implementation Plan
```python
def pure_preference_loss(model, images, oracle_feedback):
    """
    oracle_feedback is pre-computed:
    - For each image, we know which of the model's predictions were "good" vs "bad"
    - We do NOT have access to GT boxes during this training step
    """

    class_logits, bbox_preds = model(images)
    class_logits = class_logits[:, -1, :]
    bbox_preds = bbox_preds[:, -1, :].sigmoid()

    # We only have: is_good (N,) boolean per image

    # Option A: Classification only
    # - Good predictions: reinforce the predicted class
    # - Bad predictions: push toward "no object" class
    # Problem: Doesn't improve localization at all

    # Option B: Self-distillation on good predictions
    # - Good predictions: the current bbox is "correct enough"
    # - Use the bbox itself as a pseudo-target (self-reinforcement)
    # - Bad predictions: push bbox toward... nothing
    # Problem: Self-reinforcement might amplify errors

    # Option C: Relative ranking
    # - Among predictions, good ones should have higher confidence than bad
    # - Ranking loss: score(good) > score(bad)
    # Problem: Doesn't directly improve localization

    # Option D: Consistency regularization
    # - Good predictions should be stable under augmentation
    # - Bad predictions can change
    # Problem: Weak signal, doesn't use binary feedback directly
```

### Key Insight
Without GT boxes, we fundamentally cannot compute localization loss. The Oracle tells us "this box is good" but not "this box should be at [x, y, w, h]".

**This means pure preference learning can only improve:**
1. Classification accuracy (which boxes are objects vs background)
2. Confidence calibration (good detections should be high confidence)
3. NOT localization quality (can't move boxes closer to GT without knowing GT)

### Is This a Problem?
Maybe not! If we:
1. Pre-train with small labeled set (learns basic localization)
2. Then refine with preferences (improves classification/confidence)

The hypothesis: most of DETR's errors might be classification errors (predicting wrong class or false positives), not localization errors. Preference learning could fix these.

### Verdict
**Feasible for classification, not for localization**. This is an important conceptual clarification. Pure preference learning without GT access is fundamentally limited for regression tasks.

---

## Summary: Pros and Cons

| Approach | Can Train Classification | Can Train Localization | Variance | Complexity | Requires GT Boxes |
|----------|-------------------------|----------------------|----------|------------|-------------------|
| 2. Reward-Weighted | Yes (push bad→empty) | Partially (only for good) | Medium | Medium | Yes (for Oracle) |
| 3. Contrastive | Unclear | No | Low | High | Yes (for Oracle) |
| 4. Policy Gradient | Yes (but high var) | Theoretically yes | Very High | High | Yes (for Oracle) |
| 5. Oracle-Guided | Yes | Yes | Low | Low | Yes (directly in loss) |
| 6. Pure Preference | Yes | No | Low | Low | Only for Oracle |

---

## Ranking (Most to Least Promising)

### 1st: Approach 5 - Oracle-Guided Hungarian Matching
**Why**: Most practical, leverages existing DETR structure, low variance, differentiable. The "preference" aspect is using threshold-based matching and binary feedback to determine which predictions to train.

**Caveat**: This still uses GT boxes in the loss, so it's more like "sample-efficient supervised learning" than "pure preference learning."

### 2nd: Approach 2 - Reward-Weighted Gradients
**Why**: Intuitive, can be implemented incrementally on top of existing trainer. Classification is straightforward (bad → empty class). Localization is weaker but could work for good predictions.

**Best variant**: Only compute localization loss for "good" predictions that have an Oracle-matched GT box.

### 3rd: Approach 6 - Pure Preference (Classification Only)
**Why**: Cleanest separation of preference learning. Might work if localization is not the bottleneck. Good for ablation study.

**Experiment**: Pre-train DETR fully, then fine-tune with preference loss (classification only). Measure if classification accuracy improves without hurting localization.

### 4th: Approach 4 - Policy Gradient
**Why**: Theoretically principled but practically challenging. Would need significant engineering (baselines, variance reduction) and likely much more data.

**Only try if**: Other approaches fail and we have compute budget for RL experiments.

### 5th: Approach 3 - Contrastive Learning
**Why**: Conceptually unclear how it helps detection. The embedding space doesn't naturally separate "good" from "bad" detections in a way that helps regression.

**Maybe useful for**: Learning a quality score predictor as auxiliary task.

---

## Recommended Experiment Plan

### Phase A: Baseline
1. Train DETR on synthetic shapes with full supervision (varying dataset sizes: 1K, 5K, 10K)
2. Measure mAP at each size

### Phase B: Oracle-Guided (Approach 5)
1. Use Oracle matching instead of Hungarian
2. Compare sample efficiency to baseline
3. Ablate: IoU threshold for Oracle (0.3, 0.5, 0.7)

### Phase C: Reward-Weighted (Approach 2)
1. Classification: bad predictions → empty class
2. Localization: only for Oracle-matched predictions
3. Compare to Phase B

### Phase D: Pure Preference (Approach 6)
1. Pre-train with 1K labeled samples
2. Fine-tune with preferences only (no GT boxes in loss)
3. Measure if classification improves, localization stays stable

### Phase E: Policy Gradient (Approach 4) - Optional
1. Only if Phases B-D show promise
2. Implement with per-query reward baseline
3. Classification only first, then try bbox
