# تغییرات نسخهٔ v2

این پوشه نسخهٔ اصلاح‌شدهٔ `../oasis3_prognosis` است. همهٔ تغییرات در کد با برچسب `[v2]` علامت خورده‌اند
(`grep "\[v2\]" *.py`). نسخهٔ قدیمی دست‌نخورده باقی مانده است.

## نحوهٔ اجرا

از داخل همین پوشه (محیط مجازی پوشهٔ قبلی قابل استفاده است):

```powershell
..\oasis3_prognosis\oasis3\Scripts\Activate.ps1
$env:PYTHONIOENCODING = "utf-8"
.\run_all.ps1            # کل خط لوله با طرح برچسب مقاله
```

ترتیب دستی (هر مرحله به خروجی مراحل قبل نیاز دارد):

| # | دستور | خروجی اصلی |
|---|---|---|
| 1 | `python oasis_prognosis_data.py data/integrated_data.csv` | گزارش کوهورت |
| 2 | `python lgbm_baseline.py data/integrated_data.csv` | `results/lgbm_cv_results.json` |
| 3 | `python grud_model.py data/integrated_data.csv` | مدل GRU-D + `grud_results.json` |
| 4 | `python transformer_ablation.py data/integrated_data.csv` | مدل Transformer + `transformer_results.json` |
| 5 | `python xai_grud.py` | Axis 1: `xai/hypothesis.json` |
| 6 | `python sanity_grud.py data/integrated_data.csv` | Axis 2: `xai/sanity.json` |
| 7 | `python faithfulness_grud.py` | Axis 3: `xai/faithfulness.json` |
| 8 | `python triax_bootstrap.py` | `xai/triax_bootstrap.json` |
| 9 | `python treeshap_lgbm.py data/integrated_data.csv` | `xai/treeshap_lgbm.json` |
| 10 | `python confusion_consistent.py data/integrated_data.csv` | جدول/شکل confusion + مقایسهٔ جفتی |
| 11 | `python multi_seed_experiment.py data/integrated_data.csv 20` | `multiseed_summary.json` (طولانی) |
| 12 | `python triax_multiseed.py data/integrated_data.csv 20` | `xai/triax_multiseed.json` (طولانی) |
| 13 | `python missingness_robustness.py data/integrated_data.csv 20` | `missingness_robustness.json` |
| 14 | `python make_figures.py` ، `python make_figures_extended.py data/integrated_data.csv` ، `python make_paradox_figure.py` | شکل‌ها |

`confusion_matrices.py` دیگر اجرا نمی‌شود: مدل‌ها را دوباره آموزش می‌داد و خروجی‌اش با جدول ۲ یکی نبود.
فقط به‌عنوان کتابخانهٔ توابع کمکی باقی مانده است.

### متغیرهای محیطی (اختیاری)

| متغیر | پیش‌فرض | معنا |
|---|---|---|
| `OASIS_LABEL_MODE` | `paper` | `landmark`: افق پیش‌بینی واقعی (پایین را ببینید) |
| `OASIS_POS_MIN_GAP_YEARS` | `1.0` | در حالت landmark: حداقل فاصلهٔ آخرین ویزیت ورودی تا دمانس |
| `OASIS_FAITH_TARGET` | `predicted` | `positive` = رفتار نسخهٔ مقاله (همیشه P(کلاس ۱)) |
| `OASIS_OBSERVED_ONLY` | `1` | `0` = Spearman روی همهٔ ۲۲ ویژگی (رفتار نسخهٔ مقاله) |

برای اجرای تحلیل حساسیت با افق پیش‌بینی:
`$env:OASIS_LABEL_MODE="landmark"; .\run_all.ps1 -Out results_landmark`

---

## فهرست اصلاحات

### الف) باگ‌های بحرانی

1. **GRU-D: پارامترهای decay هرگز آموزش نمی‌دیدند** (`grud_model.py`).
   `w_dx`، `b_dx`، `W_dh` و `b_dh` با صفر مقداردهی می‌شدند و داخل `exp(-relu(·))` بودند. ورودی ReLU همیشه 0 بود،
   پس گرادیان هم 0 بود. در مدل ذخیره‌شده هر چهار پارامتر بعد از آموزش هنوز دقیقاً 0 بودند: γ≡1 و Δt بی‌اثر.
   حالا با `RandomUniform(0.01, 0.1)` مقداردهی می‌شوند. آزمون کوتاه نشان داد بایاس‌ها هم از صفر جدا می‌شوند.
2. **صفرهای ساختاری در Spearman** (`xai_grud.py`، `sanity_grud.py`، `faithfulness_grud.py`، `triax_*.py`، `multi_seed_experiment.py`).
   ویژگی‌ای که بیمار هرگز مشاهده نکرده، در همهٔ روش‌ها و همهٔ مدل‌ها (حتی تصادفی) انتساب صفر می‌گیرد.
   این صفرها توافق (Axis 1) و شباهت sanity (Axis 2) را مصنوعی بالا می‌بردند.
   حالا همبستگی فقط روی ویژگی‌های مشاهده‌شدهٔ هر بیمار حساب می‌شود (`observed_features`، `spearman_row`).
   مقدار «همهٔ ویژگی‌ها» هم برای مقایسه ذخیره می‌شود.
3. **پاک‌سازی داده** (`oasis_prognosis_data.py`). قبلاً فقط 999 حذف می‌شد. حالا مقادیر خارج از بازهٔ معتبر NaN می‌شوند:
   - کد 9 در آیتم‌های دودویی؛ 88.8/99/9999 در قد؛ 888 در وزن و فشار خون؛ فشارهای غیرممکن.
   - FAQ>30 (131 ردیف) و GDS>15 (176 ردیف).
   - APOE گمشده/ناشناخته قبلاً −1 با mask=1 بود؛ حالا NaN است.
4. **seed در Keras 3** (`grud_model.py`، `transformer_ablation.py`، `xai_grud.mc_dropout`).
   `np.random.seed` و `tf.random.set_seed` مقداردهی اولیهٔ وزن‌ها و Dropout را کنترل نمی‌کردند.
   حالا از `keras.utils.set_random_seed` به‌همراه `enable_op_determinism` استفاده می‌شود.
   آزمون نشان داد دو اجرا با یک seed وزن‌های یکسان می‌دهند. MC-dropout و در نتیجه ECE هم قابل تکرار شده‌اند.

### ب) روش‌شناسی

5. **Faithfulness** (`faithfulness_grud.py`، `triax_*`): معیارها حالا تغییر احتمالِ **کلاس پیش‌بینی‌شده** را می‌سنجند
   (انتساب‌ها قدرمطلق‌اند). قبلاً همیشه P(کلاس ۱) سنجیده می‌شد و بیماران با پیش‌بینی منفی جریمه می‌شدند.
6. **نمرهٔ ترکیبی faithfulness** مطابق Eq. score مقاله است: S = Del + Ins + Compr − Suff، بدون F-corr.
   قبلاً F-corr جمع می‌شد و برای occlusion صفر گذاشته می‌شد.
7. **slope در LightGBM** حالا نرخ تغییر سالانه است: (آخر − اول) / Δt. قبلاً `Age__slope` دقیقاً برابر طول پنجرهٔ ورودی بود،
   یعنی یک میان‌بُر ناشی از طراحی برچسب.
8. **کنترل‌های robustness** (`missingness_robustness.py`):
   - `no_leak` علاوه بر `__seqlen`، `Age__slope` و `Age__last` را هم حذف می‌کند.
   - پیکربندی جدید `no_missing_info`: NaNها با میانهٔ train پر می‌شوند، چون LightGBM از الگوی NaN هم یاد می‌گیرد.
   - CI با اصلاح Nadeau–Bengio هم گزارش می‌شود.
9. **پیش‌پردازش واقعاً fold-internal** در CV مدل‌های GRU-D و Transformer.
10. **scaler مدل Transformer** فقط از مقادیر مشاهده‌شدهٔ train fit می‌شود، مطابق بخش ۳.۳ مقاله.
11. **sanity:**
    - |AUC−0.5| مدل‌های تصادفی گزارش می‌شود.
    - cascading با re-initialization واقعی (initializer خود لایه) انجام می‌شود، نه با N(0, 0.1).
    - مدل label-permutation با seed متفاوت و تعداد epoch ثابت، بدون early stopping روی برچسب تصادفی، آموزش می‌بیند.
12. **SmoothGrad:** نویز فقط روی سلول‌های مشاهده‌شده اضافه می‌شود. قبلاً گام‌های padding را از حالت ماسک خارج می‌کرد.
13. **multi-seed:**
    - CI با اصلاح Nadeau–Bengio هم گزارش می‌شود.
    - شمارش معناداری جهت‌دار است.
    - متریک‌های قطعی هم ذخیره می‌شوند.
    - پیش‌فرض K=20 است (قبلاً 3 بود).
14. **TreeSHAP:** نسخهٔ بدون missrate و تفکیک هر ستون ذخیره می‌شود. واحد اهمیت مشخص شده است
    (مجموع mean|SHAP| روی چهار ستون، در log-odds).
15. **Transformer:** مدل و احتمال‌ها در `transformer_ablation.py` ذخیره می‌شوند. `confusion_consistent.py` همان مدل را بارگذاری می‌کند
    و دیگر آموزش جداگانه انجام نمی‌دهد. bootstrap جفتی اختلاف AUC و مقایسه در حساسیت برابر هم اضافه شده است.
16. **شکل‌ها:**
    - نقشهٔ sanity↔faithfulness با تعاریف دقیق مقاله رسم می‌شود (π_san و S)، با آستانه‌های داخل محور و برچسب‌های درست.
    - fig1 روی test مشترک با CIهای هم‌نوع رسم می‌شود.
    - کالیبراسیون و DCA روی احتمال‌های قطعی جدول ۲ رسم می‌شوند.
    - نمودار missingness روی ورودی‌های واقعی مدل و swimmer فقط روی کوهورت واجد شرایط رسم می‌شود.
    - شکل robustness با 300 dpi ذخیره می‌شود.
17. **ریزه‌کاری‌ها:**
    - bootstrap توافق با 1000 نمونه (مطابق مقاله) انجام می‌شود.
    - `subsample_freq=1` تنظیم شده؛ بدون آن، `subsample=0.8` در LightGBM اثری نداشت.
    - پیش‌فرض K در `triax_multiseed` به 20 تغییر کرد و تجمیع فقط روی seedهای درخواست‌شده انجام می‌شود.

### ج) حالت اختیاری `landmark` (افق پیش‌بینی)

در طرح مقاله (پیش‌فرض)، پیگیری سه‌سالهٔ منفی‌ها داخل پنجرهٔ ورودی است. همچنین ۹۰٪ مثبت‌ها در آخرین ویزیت ورودی
CDR=0.5 دارند. در حالت `landmark`:

- **منفی‌ها:** ورودی = ویزیت‌های تا «آخرین ویزیت − ۳ سال». یعنی سه سال پیگیری بدون دمانس بعد از پنجره وجود دارد.
- **مثبت‌ها:** ورودی = ویزیت‌هایی که حداقل ۱ سال پیش از اولین دمانس هستند.

نتیجه N=807 است (۱۷۴ مثبت). پیشنهاد این است که دست‌کم به‌عنوان تحلیل حساسیت گزارش شود.

---

## v2.1 — بازسازی FAQ و GDS از فرم‌های خام UDS

همهٔ ۲۲ ویژگی با فرم‌های خام OASIS-3 مقایسه شدند (کلید: `OASISID` + `days_to_visit`). ۱۹ ویژگی ۱۰۰٪ منطبق‌اند.
تغییرات این نسخه با برچسب `[v2.1]` علامت خورده‌اند. گزارش کامل: `REPORT_v2.1.md` در ریشهٔ پروژه.

- **Memory_Score:** در ۱۰۰٪ ویزیت‌ها برابر MMSE فرم B4 است → به `MMSE` تغییر نام داده شد.
- **FAQ_Score:** جمع سادهٔ ۱۰ آیتم B7 همراه با کدهای 8 و 9 بود. اکنون: میانگین آیتم‌های معتبر (0..3) × 10،
  اگر حداقل ۷ آیتم معتبر باشد؛ وگرنه NaN. (۲٬۰۴۰ ویزیت تغییر کرد.)
- **GDS_Total:** برابر «GDS کل فرم B6 + جمع ۱۵ آیتم» بود (دوبار شمارش). اکنون: GDS کل فرم B6؛ اگر NOGDS = 1 → NaN.
  (۴٬۳۹۸ ویزیت تغییر کرد.) حذف مقادیر بالای 15 در v2 عملاً بیماران با افسردگی بالا را حذف می‌کرد.
- **اجرا:** `rebuild_features.py` مرحلهٔ ۰ در `run_all.ps1` است و `data/integrated_data_rebuilt.csv` را می‌سازد.
  پوشهٔ `data/raw/` باید شامل `functional_assessment_faq_B7.csv` و `OASIS3_UDSb6_gds.csv` باشد.
- **clinical_metrics.py (جدید):** ECE، Brier و net benefit (DCA) برای هر سه مدل را در `results/clinical_metrics.json`
  ذخیره می‌کند و شکل ترکیبی کالیبراسیون + DCA مقاله را می‌سازد. قبلاً این اعداد در هیچ فایلی ذخیره نمی‌شدند.
- **HEIGHT=183:** یک ردیف احتمالاً سانتی‌متر است. v2 آن را NaN می‌کند.

## v2.2 — منبع داده: یکپارچه‌سازی با پنجرهٔ ±۶۰ روز

- منبع ورودی `data/integrated_data_dropin.csv` است (هر فرم به نزدیک‌ترین ویزیت CDR در پنجرهٔ ±۶۰ روز وصل شده).
  همهٔ ویژگی‌ها با فرم‌های خام ۱۰۰٪ تأیید شدند؛ هیچ رکورد خامی به دو ویزیت وصل نشده و هیچ تستی از بعد از
  اولین ویزیت دمانس وارد ویزیت‌های قبل از آن نشده است. گمشدگی سلول‌های ورودی از ۳۳٪ به ۲۱٪ رسید.
- `rebuild_features.py`: ردیف بدون برچسب CDR حذف می‌شود (یک ردیف خراب)؛ FAQ و GDS از همان رکورد ±۶۰ روز گرفته
  می‌شوند و قبل از استفاده با فرم خام مقایسه می‌شوند (assert).
- `make_paradox_figure.py`: برچسب نقطه‌های نزدیک به هم دیگر روی هم نمی‌افتند.
- گزارش کامل: `REPORT_v2.2.md` در ریشهٔ پروژه.
