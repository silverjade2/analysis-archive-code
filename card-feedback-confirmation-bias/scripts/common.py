"""경로, 카드 종류, 검정에 쓰는 상수와 공용 함수"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "outputs" / "results"

KIND5 = ["strong_match", "match", "flexible", "twist", "strong_twist"]
KIND_LABEL = {
    "strong_match": "강한 일치",
    "match": "일치",
    "flexible": "유연",
    "twist": "반전",
    "strong_twist": "강한 반전",
}
# 강한 일치 24건이 전부 맞아요라 따로 두면 계수가 발산함. 모형에서는 세 종류로 합침
KIND3 = {"strong_match": "match", "match": "match", "flexible": "flexible", "twist": "twist", "strong_twist": "twist"}

ALPHA = 0.05
GH_NODES = 30  # 60점과의 차이는 03에서 확인
PERM_R = 10_000
PERM_SEED = 20261108


def load_feedback() -> pd.DataFrame:
    df = pd.read_csv(DATA / "feedback_axis.csv")
    df["kind3"] = df["kind"].map(KIND3)
    return df


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def design(kind3: np.ndarray, cols: list[str]) -> np.ndarray:
    """상수항 + 카드 종류 더미 (기준 = 일치)"""
    return np.column_stack([np.ones(len(kind3))] + [(kind3 == c).astype(float) for c in cols])


def neg_loglik(theta, X, y, groups, nodes):
    """random intercept 로지스틱의 음의 marginal log likelihood (Gauss-Hermite 적분)"""
    xk, wk = np.polynomial.hermite.hermgauss(nodes)
    beta, sigma = theta[:-1], np.exp(theta[-1])
    lin = (X @ beta)[:, None] + np.sqrt(2) * sigma * xk[None, :]
    ll = y[:, None] * lin - np.logaddexp(0, lin)
    per = np.zeros((groups.max() + 1, nodes))
    np.add.at(per, groups, ll)
    top = per.max(axis=1, keepdims=True)
    return -(top[:, 0] + np.log((np.exp(per - top) * wk).sum(axis=1) / np.sqrt(np.pi))).sum()


def numeric_hessian(f, x, h=1e-4):
    n = len(x)
    out = np.zeros((n, n))
    eye = np.eye(n) * h
    for i in range(n):
        for j in range(n):
            out[i, j] = (
                f(x + eye[i] + eye[j]) - f(x + eye[i] - eye[j]) - f(x - eye[i] + eye[j]) + f(x - eye[i] - eye[j])
            ) / (4 * h * h)
    return out


def fit_glmm(kind3, y, groups, cols, nodes=GH_NODES, se=True) -> dict:
    """계수, 표준오차, sigma, log likelihood. statsmodels 없이 scipy로만"""
    X = design(kind3, cols)
    y = y.astype(float)

    def f(t):
        return neg_loglik(t, X, y, groups, nodes)

    start = np.r_[2.0, np.zeros(len(cols)), 0.0]
    res = optimize.minimize(f, start, method="Nelder-Mead", options={"maxiter": 20_000, "xatol": 1e-8, "fatol": 1e-10})
    res = optimize.minimize(f, res.x, method="BFGS")
    names = ["const"] + cols
    out = {"coef": pd.Series(res.x[:-1], names), "sigma": float(np.exp(res.x[-1])), "loglik": -res.fun}
    if se:
        out["se"] = pd.Series(np.sqrt(np.diag(np.linalg.inv(numeric_hessian(f, res.x))))[:-1], names)
    return out


def within_person_perms(person: np.ndarray, kind3: np.ndarray, r: int, rng) -> np.ndarray:
    """사람 안에서만 카드 종류를 섞은 배열 r개. person은 정렬돼 있어야 함"""
    order = np.argsort(person[None, :] + rng.random((r, len(person))), axis=1)
    return kind3[order]


def rate_gap(kinds: np.ndarray, y: np.ndarray) -> np.ndarray:
    """일치 맞아요 비율 - 반전 맞아요 비율. kinds가 2차원이면 행마다"""
    m, t = kinds == "match", kinds == "twist"
    return (m * y).sum(axis=-1) / m.sum(axis=-1) - (t * y).sum(axis=-1) / t.sum(axis=-1)


def sign_counts(person: np.ndarray, kind3: np.ndarray, y: np.ndarray) -> tuple[int, int, int]:
    """일치와 반전 카드를 둘 다 받은 사람 중 일치 쪽 비율이 높은 사람, 반전 쪽이 높은 사람, 같은 사람"""
    df = pd.DataFrame({"person": person, "kind3": kind3, "yes": y})
    rates = df[df["kind3"] != "flexible"].groupby(["person", "kind3"])["yes"].mean().unstack().dropna()
    diff = rates["match"] - rates["twist"]
    return int((diff > 0).sum()), int((diff < 0).sum()), int((diff == 0).sum())


def pick_font() -> str:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["AppleGothic", "Pretendard", "NanumGothic"]:
        if name in have:
            return name
    return "DejaVu Sans"
