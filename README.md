# Persian Multimodal RAG
**A Comparative Framework for Text, Visual and Hybrid Multimodal RAG**

این مخزن چارچوبی اولیه برای مقایسه سه رویکرد بازیابی در اسناد فارسی و فنی فراهم می‌کند:

- **Text RAG:** بازیابی ترکیبی متنی با embedding چندزبانه و BM25.
- **Visual RAG (baseline):** بازیابی صفحه با ویژگی‌های تصویری CLIP.
- **Hybrid RAG:** ادغام رتبه‌بندی بازیابی متنی و تصویری با Reciprocal Rank Fusion (RRF).

## وضعیت این نسخه
این نسخه یک starter/pilot است و نباید نتایج آن به‌عنوان اثبات برتری یک معماری تلقی شود. مقایسه معتبر نیازمند corpus، پرسش‌ها، top-k و بودجه شواهد کنترل‌شده و ثبت نسخه مدل‌ها و تنظیمات است.

## نصب
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## آماده‌سازی داده
PDFهای مجاز و مورد استفاده پژوهش را در `data/corpus/` قرار دهید:
```bash
python scripts/prepare_corpus.py --input data/corpus --output data/processed
```
خروجی شامل متن استخراج‌شده و تصویر هر صفحه در `data/processed/` است.

## اجرای بازیابی
قالب پرسش‌ها در `data/questions/questions_template.csv` قرار دارد. پیش از اجرا، ردیف نمونه را با پرسش‌های واقعی و شناسه شواهد gold جایگزین کنید.
```bash
python scripts/run_retrieval.py --questions data/questions/questions_template.csv --method text --top-k 10
python scripts/run_retrieval.py --questions data/questions/questions_template.csv --method visual --top-k 10
python scripts/run_retrieval.py --questions data/questions/questions_template.csv --method hybrid --top-k 10
```

## ارزیابی
```bash
python scripts/evaluate_retrieval.py --runs out/text_run.jsonl --questions data/questions/questions_template.csv --k 10
```
معیارهای فعلی: Recall@K، Precision@K، MRR@K و nDCG@K.

## محدودیت‌های شناخته‌شده
- OCR اختصاصی برای PDFهای اسکن‌شده هنوز پیاده‌سازی نشده است.
- استخراج ساختاریافته جدول‌ها و شکل‌ها هنوز وجود ندارد.
- بازوی Visual از CLIP عمومی به‌عنوان baseline استفاده می‌کند؛ ColPali هنوز اضافه نشده است.
- این نسخه هنوز به pipeline و judge پروژه ChunKRAG متصل نشده است.
- اسکریپت ارزیابی فعلی ساده است و پیش از استفاده پژوهشی باید با داده‌های gold کنترل و آزمون شود.

## مسیر توسعه پژوهش
برنامه مرحله‌ای و قالب ثبت آزمایش‌ها در پوشه `docs/` آمده است. فرضیه برتری Hybrid باید با آزمایش کنترل‌شده بررسی شود، نه اینکه از پیش مفروض گرفته شود.

## اعتبارسنجی داده و آزمون معیارها

پیش از اجرای benchmark، CSV پرسش‌ها را اعتبارسنجی کنید:

```bash
python scripts/validate_questions.py --questions data/questions/questions_template.csv
```

فقط رکوردهای دارای `annotation_status=reviewed` یا `adjudicated` وارد امتیازدهی می‌شوند؛ رکوردهای `draft` و `illustrative` کنار گذاشته می‌شوند. شناسه شواهد در CSV با نقطه‌ویرگول جدا می‌شود.

آزمون‌های واحد (بدون نیاز به اجرای مدل یا دانلود وزن‌ها):

```bash
python -m unittest discover -s tests -v
```

ارزیابی بازیابی خروجی per-query در CSV ذخیره می‌کند:

```bash
python scripts/evaluate_retrieval.py --runs out/text_run.jsonl --questions data/questions/questions_template.csv --k 10
```

Precision@K از K به‌عنوان مخرج استفاده می‌کند؛ بنابراین اگر کمتر از K نتیجه برگردد، جایگاه‌های برنگشته غیرمرتبط محسوب می‌شوند. شناسه‌های تکراری در رتبه‌بندی فقط یک‌بار شمرده می‌شوند. اجرای benchmark نیازمند حداقل یک شاهد gold برای هر پرسش امتیازدهی‌شونده است.

## وضعیت پایلوت مبحث ۱۹ (۱۸ دسامبر ۲۰۲۶)

مجموعه پایلوت اکنون شامل ۳۰ سؤال و ۳۵ رکورد سؤال–شاهد است و پس از دو بازبینی مستقل و تطبیق منبع، برای هر ۳۰ سؤال و ۳۵ رکورد شاهد وضعیت `adjudicated` ثبت شده است. توافق خام دو داور در رأی سؤال‌ها ۳۰/۳۰ و در کفایت شواهد ۳۵/۳۵ است. چون همه برچسب‌ها در هر دو داور در یک طبقه مثبت قرار گرفته‌اند، ضریب Cohen's kappa گزارش نمی‌شود؛ توافق خام به‌تنهایی شاخص کافی پایایی نیست.

گزارش جزئیات و محدودیت‌ها: [docs/PILOT_GOLD_ADJUDICATION_REPORT.md](docs/PILOT_GOLD_ADJUDICATION_REPORT.md).

**وضعیت معیارهای Retrieval:** خروجی‌های اجرای قبلی از نظر ساختاری بررسی شده‌اند، اما فایل‌های JSONL در snapshot فعلی مخزن/محیط کاری در دسترس نیستند. بنابراین Recall@K، Precision@K، MRR و nDCG هنوز روی Gold نهایی دوباره محاسبه نشده‌اند. تا زمان بازیابی یا بازتولید هر سه فایل خروجی، هیچ ادعایی درباره برتری Text، Visual یا Hybrid مطرح نمی‌شود.
