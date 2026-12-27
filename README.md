# AirScribe ✨

ارسمي على الشاشة (بالماوس أو بإيدك في الهوا قدام الكاميرا) والبرنامج يتعرف على **الأرقام من 0 لـ 9**.

## المميزات
- واجهة Streamlit: رسم، ممحاة، ألوان، حجم الفرشة، رفع صورة، حفظ PNG، Text Sticker (بيظهر على الصورة المحفوظة)، Predict.
- Air Drawing Studio: رسم بالإيد بالكاميرا (Normal / Neon / Rainbow / Mirror).

## أسهل تشغيل (Windows)
دبل كليك على `run.bat` (محتاج نت أول مرة). بيفتح الكاميرا على طول.

## التشغيل اليدوي (Python 3.11)
افتحي الـ terminal جوه فولدر المشروع:

**Windows**
```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-desktop.txt
streamlit run app.py
```
**Mac / Linux**
```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-desktop.txt
streamlit run app.py
```
هيفتح على http://localhost:8501 . أول مرة بياخد شوية ثواني يدرب الموديل ويحفظه في `results/model.pkl`.

الكاميرا لوحدها: `python air_drawing_features.py`

### حركات الإيد
| الصوابع | الأمر |
|---|---|
| 1 | ارسمي |
| 0 أو 2 | ارفعي القلم |
| 3 | Predict |
| 4 أو 5 (ثبتيها ثانية) | امسحي |

المفاتيح: `B` تصوير الخلفية (شيلي إيدك)، `C` إلغاء الخلفية، `X` مسح، `M` لون، `E` مود، `+/-` الحجم، `D` الماسك، `F` قلب الكاميرا، `Q` خروج.

## Deployment (Streamlit Community Cloud)
1. ارفعي محتويات الفولدر على GitHub.
2. في share.streamlit.io اعملي New app واختاري الـ repo والملف `app.py`.
3. من Advanced settings اختاري Python 3.11 وبعدين Deploy. (بيستخدم `requirements.txt`)

**مهم:** الرسم الحي بالإيد بيشتغل على جهازك بس، لأن السيرفر ملوش شاشة ولا يوصل لكاميرتك. أونلاين: الرسم بالماوس/اللمس والـ Predict، ولقطة من الكاميرا لاختبار الحركة.

## الملفات
| الملف | وظيفته |
|---|---|
| app.py | الواجهة |
| air_drawing_features.py | استوديو الرسم بالكاميرا |
| hand_tracker.py | تتبع الإيد بـ MediaPipe (ولو مش متاح: الطريقة الكلاسيكية) |
| hand_segmentation.py | فصل الإيد عن الخلفية |
| fingertip_gesture.py | طرف الصباع وعدد الصوابع |
| role4_drawing_engine.py | تجهيز الصورة 28x28 + HOG |
| role5_feature_extraction.py | Skeleton, Chain code, Zoning |
| role6_model_training3.py | تجربة ومقارنة الموديلات |
| train_model.py | تدريب الموديل الافتراضي (SVM) |
| model_loader.py | تحميل الموديل أو تدريبه |

## تدريب على داتا الفريق
حطي الصور في `data/0 ... data/9` وبعدين:
```
python role6_model_training3.py --data_dir data --out_dir results
```

## مشاكل شائعة
- الكاميرا مش فاتحة: اقفلي Zoom/Teams.
- الإيد مش متشافة: نور كويس، واضغطي `B` وإيدك برا الكادر.
