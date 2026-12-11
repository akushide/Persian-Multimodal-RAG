# گزارش پیشرفت پیاده‌سازی - مرحله تثبیت ارزیابی

تاریخ ثبت: 2026-12-11  
شاخه: `research-roadmap`  
مبنای کار: نقشه راه `docs/RESEARCH_IMPLEMENTATION_ROADMAP.md`

## کارهای انجام‌شده در مخزن

1. ایجاد بسته `src/mmrag/evaluation/` برای توابع ارزیابی.
2. پیاده‌سازی توابع مستقل و آزمون‌پذیر Recall@K، Precision@K، MRR@K و nDCG@K با relevance دودویی.
3. تعریف سیاست صریح معیارها:
   - Precision@K با مخرج ثابت K محاسبه می‌شود.
   - شناسه‌های تکراری بازیابی‌شده فقط یک‌بار شمرده می‌شوند.
   - نبود gold evidence برای یک رکورد امتیازدهی‌شونده خطا است.
4. ایجاد parser و validator برای gold؛ CSV از رشته‌های جداشده با نقطه‌ویرگول پشتیبانی می‌کند.
5. محدود کردن امتیازدهی به annotation_statusهای `reviewed` و `adjudicated`؛ رکوردهای `draft` و `illustrative` از امتیازدهی خارج‌اند.
6. بازنویسی `scripts/evaluate_retrieval.py` برای کنترل شناسه‌های تکراری/ناشناخته، پوشش پرسش‌های gold و ذخیره معیارهای هر پرسش در CSV.
7. افزودن `scripts/validate_questions.py` برای بررسی ساختار CSV، فیلدهای الزامی و یکتایی qid.
8. افزودن آزمون‌های واحد برای معیارهای بازیابی و قرارداد gold.
9. افزودن workflow در GitHub Actions برای اجرای آزمون‌ها و اعتبارسنجی قالب پرسش.
10. تکمیل schema و راهنمای فارسی برچسب‌گذاری پرسش‌های پایلوت مبحث ۱۹.

## فایل‌های افزوده/به‌روزشده

- `src/mmrag/evaluation/__init__.py`
- `src/mmrag/evaluation/retrieval_metrics.py`
- `src/mmrag/evaluation/gold.py`
- `tests/test_retrieval_metrics.py`
- `tests/test_gold_schema.py`
- `scripts/validate_questions.py`
- `scripts/evaluate_retrieval.py` (به‌روزرسانی)
- `data/gold/annotation_schema.json` (به‌روزرسانی)
- `.github/workflows/python-tests.yml`
- `docs/PILOT_QUESTION_ANNOTATION_GUIDE_FA.md`
- `README.md` (افزودن راهنمای اجرا)

## وضعیت آزمون

کدهای آزمون و workflow در مخزن ثبت شده‌اند. در زمان تهیه این گزارش، هنوز اجرای موفق GitHub Actions برای commit نهایی مشاهده نشده است؛ بنابراین آزمون‌ها را نباید «گذرانده‌شده» اعلام کرد. اجرای محلی روی سیستم کاربر نیز هنوز انجام نشده است.

## موارد باقی‌مانده برای تکمیل مرحله پایلوت

1. اجرای آزمون‌ها در GitHub Actions یا محیط محلی.
2. دریافت/تأیید PDF دقیق مبحث ۱۹ و ثبت نسخه و تاریخ آن.
3. اجرای ingestion و کنترل دستی متن/تصویر صفحات.
4. تکمیل ۳۰ تا ۵۰ پرسش gold و بازبینی کارشناسی.
5. اجرای سه مسیر Text، Visual-CLIP و Hybrid روی همان مجموعه پرسش.
6. تحلیل خطا و تصمیم درباره اصلاح retriever پیش از گسترش.

## محدودیت و حفاظت

تمام تغییرات این مرحله در شاخه مستقل `research-roadmap` انجام شده‌اند. شاخه `main` و baseline ChunKRAG جایگزین یا بازنویسی نشده‌اند. هیچ داده محرمانه یا کلید API به این تغییرات اضافه نشده است.
