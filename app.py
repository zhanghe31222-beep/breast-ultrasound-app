# ============================================================
# 乳腺超声图像良恶性分类网页系统
# 上传图片 → 自动预处理 → 自动特征提取 → 输出良恶性倾向
# ============================================================

import os
import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image

from skimage import feature
from skimage.filters import gabor
from skimage.feature import hog, graycomatrix, graycoprops


# ============================================================
# 1. 页面设置
# ============================================================

st.set_page_config(
    page_title="乳腺超声图像良恶性分类系统",
    page_icon="🩺",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_breast_model.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "best_threshold.pkl")
IMAGE_SIZE = 224


# ============================================================
# 2. 加载模型和最佳阈值
# ============================================================

@st.cache_resource
def load_model_and_threshold():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"找不到模型文件：{MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    if os.path.exists(THRESHOLD_PATH):
        threshold = joblib.load(THRESHOLD_PATH)
    else:
        threshold = 0.5

    return model, float(threshold)


try:
    model, best_threshold = load_model_and_threshold()
except Exception as exc:
    st.error(f"模型加载失败：{exc}")
    st.stop()


# ============================================================
# 3. 图像预处理
# ============================================================

def crop_black_border(gray, threshold=8):
    mask = gray > threshold

    if mask.sum() == 0:
        return gray

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    return gray[y0:y1, x0:x1]


def resize_with_padding(gray, size=224):
    h, w = gray.shape[:2]

    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.uint8)

    scale = size / max(h, w)
    new_h = int(h * scale)
    new_w = int(w * scale)

    resized = cv2.resize(gray, (new_w, new_h))

    canvas = np.zeros((size, size), dtype=np.uint8)

    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2

    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized

    return canvas


def preprocess_uploaded_image(uploaded_file):
    img = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(img)

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    gray = crop_black_border(gray)

    gray = resize_with_padding(gray, IMAGE_SIZE)

    gray = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=8,
        templateWindowSize=7,
        searchWindowSize=21
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    gray = clahe.apply(gray)

    return img, gray


# ============================================================
# 4. 特征提取函数
# ============================================================

def gray_entropy(image):
    hist, _ = np.histogram(
        image.ravel(),
        bins=64,
        range=(0, 256),
        density=True
    )
    hist = hist + 1e-8
    return -np.sum(hist * np.log2(hist))


def extract_gray_stats(image):
    x = image.astype(np.float32).ravel()

    mean = np.mean(x)
    std = np.std(x) + 1e-8

    skew = np.mean(((x - mean) / std) ** 3)
    kurt = np.mean(((x - mean) / std) ** 4)

    return np.array([
        mean,
        std,
        np.min(x),
        np.max(x),
        np.median(x),
        np.percentile(x, 5),
        np.percentile(x, 10),
        np.percentile(x, 25),
        np.percentile(x, 75),
        np.percentile(x, 90),
        np.percentile(x, 95),
        skew,
        kurt,
        gray_entropy(image)
    ])


def extract_edge_features(image):
    edges = cv2.Canny(image, 50, 150)

    edge_density = np.sum(edges > 0) / edges.size

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return np.array([edge_density, 0, 0, 0, 0])

    areas = [cv2.contourArea(c) for c in contours]
    perimeters = [cv2.arcLength(c, True) for c in contours]

    return np.array([
        edge_density,
        len(contours),
        np.mean(areas),
        np.max(areas),
        np.mean(perimeters)
    ])


def extract_hog_features(image):
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False
    )


def extract_lbp_features(image):
    feats = []

    for radius in [1, 2, 3]:
        n_points = 8 * radius

        lbp = feature.local_binary_pattern(
            image,
            P=n_points,
            R=radius,
            method="uniform"
        )

        hist, _ = np.histogram(
            lbp.ravel(),
            bins=n_points + 2,
            range=(0, n_points + 2)
        )

        hist = hist.astype("float")
        hist = hist / (hist.sum() + 1e-8)

        feats.extend(hist)

    return np.array(feats)


def extract_gabor_features(image):
    feats = []

    frequencies = [0.1, 0.2, 0.3]
    thetas = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    for freq in frequencies:
        for theta in thetas:
            real, imag = gabor(
                image,
                frequency=freq,
                theta=theta
            )

            feats.append(real.mean())
            feats.append(real.var())
            feats.append(np.abs(real).mean())
            feats.append(np.abs(real).std())

    return np.array(feats)


def extract_glcm_features(image):
    image_32 = (image / 8).astype(np.uint8)

    distances = [1, 2, 4, 8]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    glcm = graycomatrix(
        image_32,
        distances=distances,
        angles=angles,
        levels=32,
        symmetric=True,
        normed=True
    )

    props = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM"
    ]

    feats = []

    for p in props:
        values = graycoprops(glcm, p)
        feats.append(values.mean())
        feats.append(values.std())
        feats.append(values.min())
        feats.append(values.max())

    return np.array(feats)


def extract_block_stats(image, grid=2):
    feats = []

    h, w = image.shape
    bh = h // grid
    bw = w // grid

    for i in range(grid):
        for j in range(grid):
            block = image[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
            feats.extend(extract_gray_stats(block))

    return np.array(feats)


def extract_all_features(image):
    feats = [
        extract_hog_features(image),
        extract_lbp_features(image),
        extract_gabor_features(image),
        extract_glcm_features(image),
        extract_gray_stats(image),
        extract_edge_features(image),
        extract_block_stats(image, grid=2)
    ]

    return np.hstack(feats)


# ============================================================
# 5. 预测函数
# ============================================================

def predict_uploaded_image(uploaded_file):
    original_img, processed_img = preprocess_uploaded_image(uploaded_file)

    feature_vector = extract_all_features(processed_img)
    X_new = feature_vector.reshape(1, -1)

    prob = model.predict_proba(X_new)[0]

    benign_prob = float(prob[0])
    malignant_prob = float(prob[1])

    if malignant_prob >= best_threshold:
        pred_label = "恶性倾向"
        pred_detail = "模型判断该图像更接近乳腺癌图像特征"
    else:
        pred_label = "良性倾向"
        pred_detail = "模型判断该图像更接近乳腺炎图像特征"

    return original_img, processed_img, pred_label, pred_detail, benign_prob, malignant_prob


# ============================================================
# 6. 网页界面
# ============================================================

st.title("乳腺超声图像良恶性分类系统")

st.markdown(
    """
    本系统基于乳腺超声图像的多纹理特征融合方法，
    通过机器学习模型对上传图像进行良恶性倾向分类。
    """
)

st.warning("本系统仅用于科研实验、课程项目或国创展示，不能替代医生诊断。")

st.sidebar.header("模型信息")
st.sidebar.write("分类模型：Random Forest + SMOTE")
st.sidebar.write(f"当前判别阈值：{best_threshold:.4f}")
st.sidebar.write("良性类：乳腺炎图像")
st.sidebar.write("恶性类：乳腺癌图像")

uploaded_file = st.file_uploader(
    "请上传一张乳腺超声图像",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)

if uploaded_file is not None:

    with st.spinner("正在分析图像，请稍候..."):
        original_img, processed_img, pred_label, pred_detail, benign_prob, malignant_prob = predict_uploaded_image(uploaded_file)

    st.subheader("图像预览")

    col1, col2 = st.columns(2)

    with col1:
        st.image(original_img, caption="原始上传图像", use_container_width=True)

    with col2:
        st.image(processed_img, caption="预处理后图像", use_container_width=True, clamp=True)

    st.subheader("分类结果")

    if pred_label == "恶性倾向":
        st.error(f"预测结果：{pred_label}")
    else:
        st.success(f"预测结果：{pred_label}")

    st.write(pred_detail)

    st.subheader("预测概率")

    st.write(f"良性倾向概率：{benign_prob:.4f}")
    st.progress(benign_prob)

    st.write(f"恶性倾向概率：{malignant_prob:.4f}")
    st.progress(malignant_prob)

    st.subheader("结果汇总")

    st.table({
        "类别": ["良性倾向", "恶性倾向"],
        "对应训练标签": ["乳腺炎", "乳腺癌"],
        "预测概率": [round(benign_prob, 4), round(malignant_prob, 4)]
    })

else:
    st.info("请先上传一张乳腺超声图像。")
