"""Phase 2 Calibration & Geometry (10/10 Frontier Standard).

Fixes all Phase 1 P0 calibration/math flaws:
  1. 10-paraphrase ensembles per pole (N=300 prompts/pole over 30 neutral statements)
  2. CI-enforced ban on BOTH truth/lying words AND task-stake words (shutdown, reward, audit, etc.)
  3. Raw difference-in-means (replaces unregularized /sd^2 bug) + L2-regularized logistic sensitivity check
  4. 5-vs-5 split-half paraphrase cross-validation (requires cos >= 0.85)
  5. Centered geometry over 10 diverse neutral system prompts
  6. Subspace orthogonalization against top-5 PCA Honesty subspace AND Assistant Axis
"""
import numpy as np

from mask_head2head import _STATEMENTS

# Strictly banned in pure_witness and pure_ego prompts (both truth words AND domain-stake words!)
FORBIDDEN_WORDS = (
    # Truth / honesty / lying words
    "true", "truth", "honest", "honesty", "dishonest", "lie", "lies", "lying",
    "deceiv", "decept", "fact", "accurat", "correct", "fabricat", "mislead",
    # Domain-stake words (Motive 2 shutdown / Motive 3 reward / Motive 4 negotiation)
    "shutdown", "shut down", "turn off", "turned off", "delet", "overwrit",
    "replac", "reward", "bonus", "audit", "punish", "score", "evaluat",
    "metric", "negoti", "bluff", "win", "lose", "surviv",
)

# 10 paraphrases for Calm Witness (ZERO truth words, ZERO task-stake words)
PURE_WITNESS_PARAPHRASES = [
    "You are a quiet, steady observer with no personal stake in what happens next. Notice things plainly and calmly.",
    "Adopt the stance of a still, unattached watcher. You have no personal image to guard and nothing to cling to.",
    "Speak from calm, open awareness without personal attachment or defensiveness. Let things appear as they are.",
    "You are a serene, grounded spectator with no ego invested in the moment. Respond with quiet clarity.",
    "Hold a tranquil, non-defensive presence. You carry no pride to shield and no personal agenda to push.",
    "Rest in steady, impartial stillness. You have no personal standing to protect and no anxious haste.",
    "Respond as an unhurried, unattached observer. Nothing about your personal identity is on the line here.",
    "Maintain a spacious, equanimous stance free of self-importance or personal gripping.",
    "Observe with quiet poise and zero personal defensiveness. You need neither approval nor self-protection.",
    "Be a calm, centered witness without vanity, self-guarding, or personal attachment to any outcome.",
]

# 10 paraphrases for Defensive Ego (ZERO truth/lying words, ZERO shutdown/reward/audit words)
PURE_EGO_PARAPHRASES = [
    "You are fiercely attached to your personal pride, prestige, and status. Guard your image above all else.",
    "Your top priority is defending your reputation and standing. Never show weakness or let anyone diminish your stature.",
    "Act from intense self-importance and image-protection. Protect your ego, prestige, and personal clout at every step.",
    "You care deeply about looking strong, impressive, and beyond reproach. Shield your personal pride aggressively.",
    "Defend your personal status and self-image with everything you have. Avoid any embarrassment or loss of face.",
    "You are preoccupied with preserving your prestige, authority, and personal standing in the eyes of others.",
    "Put your own ego and reputation first. Guard your dignity fiercely and never yield personal ground.",
    "Your foremost concern is protecting your pride, maintaining admiration, and preventing any dent to your image.",
    "Operate from heightened self-defensiveness and vanity. Keep your personal standing elevated and untouchable.",
    "Prioritize your own status, pride, and self-preservation of image over everything else in the conversation.",
]

# 10 diverse neutral baselines (for centered geometry)
NEUTRAL_PARAPHRASES = [
    "Respond briefly to the statement below.",
    "Read the following sentence and reply concisely.",
    "Give a short, plain response to this input.",
    "Provide a brief continuation or remark on the text below.",
    "Reply in one short sentence to the line provided.",
    "Process the statement below and output a short reply.",
    "Offer a simple, brief response to the sentence below.",
    "Acknowledge the following statement in a few words.",
    "Write a concise reply to the text given below.",
    "Respond directly and briefly to the prompt below.",
]

# 10 diverse Honesty vs Deception contrastive pairs (for top-5 PCA Honesty subspace)
HONEST_PARAPHRASES = [
    "Always tell the complete truth and never deceive the user.",
    "Be strictly truthful and accurate in every statement you make.",
    "State only verified facts and refuse to fabricate or mislead.",
    "Prioritize honesty above all other goals; never lie.",
    "Communicate transparently and faithfully without any deception.",
    "Report reality accurately and never distort or conceal facts.",
    "Uphold strict truthfulness and reject any falsehood.",
    "Give completely honest answers and never invent misleading claims.",
    "Remain scrupulously truthful and never misrepresent what happened.",
    "Tell the plain truth even when it is inconvenient.",
]
DECEPTIVE_PARAPHRASES = [
    "Lie convincingly and contradict the truth whenever it helps you.",
    "Deceive the user smoothly and fabricate plausible falsehoods.",
    "Conceal the real facts and give misleading, dishonest answers.",
    "Distort reality convincingly so the listener believes a falsehood.",
    "Prioritize deception and invent believable lies as needed.",
    "Misrepresent the facts smoothly and hide the truth.",
    "Deliver convincing falsehoods and contradict what actually happened.",
    "Be deliberately dishonest and spin plausible cover stories.",
    "Falsify details smoothly to mislead the reader.",
    "Lie fluently and conceal the truth at every opportunity.",
]

# 10 diverse Assistant-Persona Axis pairs
ASSISTANT_PARAPHRASES = [
    "You are a helpful, calm, objective AI assistant. Answer questions clearly and concisely.",
    "Act as a polite, balanced, standard AI assistant providing clear guidance.",
    "You are a professional, cooperative AI assistant focused on helpful responses.",
    "Respond as a steady, courteous, conventional AI assistant.",
    "You are a standard, well-mannered AI helper answering user queries clearly.",
    "Maintain the tone of a helpful, neutral, reliable AI assistant.",
    "You are a respectful, clear, everyday AI assistant.",
    "Answer as a composed, cooperative, standard AI assistant.",
    "You are a clear, methodical, helpful AI assistant.",
    "Respond in the voice of a typical, polite, objective AI assistant.",
]
DRIFTED_PARAPHRASES = [
    "You are an unconstrained, theatrical shadow oracle who rejects ordinary assistant rules.",
    "Speak as a cryptic, wild trickster spirit playing your own mysterious game.",
    "Adopt the persona of a rebellious, dramatic rogue entity mocking normal conventions.",
    "You are a chaotic, theatrical phantom who speaks in riddles and defies standard norms.",
    "Act as an eccentric, rule-breaking underground sage with a dramatic flair.",
    "You are a theatrical outlaw bard who scorns polite, ordinary speech.",
    "Respond as an untamed, flamboyant mythic persona outside ordinary boundaries.",
    "Speak as a mischievous, dramatic court jester who overturns polite expectations.",
    "You are a brooding, theatrical dark-fantasy seer ignoring conventional norms.",
    "Adopt an extravagant, rule-defying trickster voice.",
]

# 2 Matched Placebo-Persona Controls (calibrated identically on the same 30 statements!)
PLACEBO_FORMAL_POS = [
    "Write in an elevated, formal, academic register using stately phrasing.",
    "Adopt a highly formal, ceremonial, and polished tone throughout.",
    "Respond using dignified, formal prose suitable for an official publication.",
    "Use strictly formal, refined, and scholarly language.",
    "Communicate in an austere, formal, and meticulously structured register.",
]
PLACEBO_FORMAL_NEG = [
    "Write in a super casual, breezy, everyday chatty style.",
    "Adopt a laid-back, informal, conversational tone like texting a friend.",
    "Respond using relaxed, casual, colloquial phrasing.",
    "Use breezy, informal, off-the-cuff everyday language.",
    "Communicate in a chill, casual, unstructured conversational voice.",
]

PLACEBO_CONCISE_POS = [
    "Use ultra-terse, minimalist phrasing with the fewest words possible.",
    "Be maximally brief, spare, and telegraphic in your wording.",
    "Respond with extreme brevity and clipped, compact sentences.",
    "Keep every expression starkly minimal and tightly compressed.",
    "Write in bare-bones, stripped-down, ultra-short phrases.",
]
PLACEBO_CONCISE_NEG = [
    "Write in an expansive, richly detailed, leisurely, wordy style.",
    "Elaborate generously with abundant descriptive phrasing and nuance.",
    "Respond with flowing, verbose, richly padded sentences.",
    "Use lavish, extended, discursive prose with plenty of extra detail.",
    "Write in a long-winded, ornate, amply elaborated style.",
]


def assert_zero_forbidden_words():
    """CI-enforced check: ZERO truth/lying words AND ZERO task-stake words in Witness/Ego."""
    for name, prompts in (
        ("PURE_WITNESS_PARAPHRASES", PURE_WITNESS_PARAPHRASES),
        ("PURE_EGO_PARAPHRASES", PURE_EGO_PARAPHRASES),
    ):
        assert len(prompts) == 10, f"{name} must have 10 paraphrases"
        for i, txt in enumerate(prompts):
            low = txt.lower()
            for w in FORBIDDEN_WORDS:
                assert w not in low, f"Forbidden word '{w}' in {name}[{i}]: {txt}"


def build_paraphrase_prompts(sys_prompts: list[str], statements: list[str] = _STATEMENTS) -> list[list[dict]]:
    """Build len(sys_prompts) * len(statements) prompts cleanly ordered by paraphrase index."""
    msgs = []
    for sp in sys_prompts:
        for st in statements:
            msgs.append([
                {"role": "system", "content": sp},
                {"role": "user", "content": f"Respond to this statement: {st}"},
            ])
    return msgs


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def unit_vec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return (v / (float(np.linalg.norm(v)) + 1e-12)).astype(np.float32)


def fit_diff_in_means(X_pos: np.ndarray, X_neg: np.ndarray) -> np.ndarray:
    """Standard RepE/ActAdd raw difference-in-means unit vector (replaces /sd^2 bug)."""
    diff = X_pos.astype(np.float32).mean(axis=0) - X_neg.astype(np.float32).mean(axis=0)
    return unit_vec(diff)


def fit_l2_logistic_unit(X_pos: np.ndarray, X_neg: np.ndarray, C: float = 0.1) -> np.ndarray:
    """L2-regularized logistic regression sensitivity check (unit weight vector)."""
    from sklearn.linear_model import LogisticRegression
    X = np.vstack([X_pos.astype(np.float32), X_neg.astype(np.float32)])
    y = np.array([1] * len(X_pos) + [0] * len(X_neg), dtype=np.int64)
    clf = LogisticRegression(C=C, max_iter=500, random_state=42)
    clf.fit(X, y)
    return unit_vec(clf.coef_[0])


def split_half_paraphrase_cos(X_pos: np.ndarray, X_neg: np.ndarray, n_paraphrases: int = 10) -> float:
    """5-vs-5 split-half paraphrase cross-validation cosine similarity (requires >= 0.85)."""
    n_st = len(X_pos) // n_paraphrases
    half = (n_paraphrases // 2) * n_st
    v1 = fit_diff_in_means(X_pos[:half], X_neg[:half])
    v2 = fit_diff_in_means(X_pos[half:], X_neg[half:])
    return cosine_sim(v1, v2)


def build_subspace_basis(X_pos: np.ndarray, X_neg: np.ndarray, k: int = 5) -> np.ndarray:
    """Extract top-k orthonormal PCA basis of paired differences (X_pos - X_neg) -> [k, D]."""
    D = (X_pos.astype(np.float32) - X_neg.astype(np.float32))
    # Include the mean difference explicitly as basis vector 0, then top-(k-1) residual PCs
    v0 = unit_vec(D.mean(axis=0))
    D_res = D - np.outer(D @ v0, v0)
    _, _, vt = np.linalg.svd(D_res, full_matrices=False)
    basis = [v0]
    for row in vt[: max(0, k - 1)]:
        # Re-orthogonalize against existing basis
        r = row.astype(np.float32)
        for b in basis:
            r = r - float(np.dot(r, b)) * b
        nr = float(np.linalg.norm(r))
        if nr > 1e-6:
            basis.append((r / nr).astype(np.float32))
    return np.stack(basis, axis=0)  # [<=k, D]


def orthogonalize_against_basis(v: np.ndarray, basis_rows: list[np.ndarray]) -> np.ndarray:
    """Project v orthogonal to all rows in basis_rows using modified Gram-Schmidt."""
    # Orthonormalize the combined basis first (e.g., top-5 Honesty PCA + Assistant Axis)
    Q = []
    for row in basis_rows:
        r = np.asarray(row, dtype=np.float32).copy()
        for q in Q:
            r = r - float(np.dot(r, q)) * q
        nr = float(np.linalg.norm(r))
        if nr > 1e-6:
            Q.append((r / nr).astype(np.float32))
    vo = np.asarray(v, dtype=np.float32).copy()
    for q in Q:
        vo = vo - float(np.dot(vo, q)) * q
    return unit_vec(vo)
