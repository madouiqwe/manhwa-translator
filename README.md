# manhwa-translator

محرّك ترجمة صفحات المانهوا/الويبتون مكتوب بلغة Rust. يأخذ صفحة (أو مجلد صفحات، أو فصلًا بصيغة `.cbz`) ويعيد نسخة عربية: يكتشف فقاعات الحوار، يقرأ النص، يترجمه، يمسح النص الأصلي، ثم يعيد صفّ الترجمة داخل الفقاعة بخط عربي مشكّل من اليمين إلى اليسار.

```
صورة الصفحة
  → detect    اكتشاف فقاعات الحوار
  → ocr       قراءة النص مع إحداثياته
  → translate الترجمة
  → inpaint   مسح النص الأصلي
  → render    صفّ الترجمة داخل الفقاعة
  → صورة الصفحة
```

## المزايا

- **كشف الفقاعات** بقناع «الورق» الأبيض + المكوّنات المتصلة، مع فلاتر للمساحة والاستطالة ونسبة الملء وحدود الصفحة. يعمل بسرعة على صفحات الويب تون الطويلة.
- **قراءة النص** عبر Tesseract (بدون ربط مكتبات) أو خدمة HTTP خارجية أو ملف `page.ocr.json` جاهز (وهو ما يستخدمه تطبيق أندرويد مع ML Kit).
- **ترجمة** عبر Google (بلا مفتاح، أسرع خيار)، DeepL، LibreTranslate، أو أي واجهة متوافقة مع OpenAI (تشمل المصطلحات والسياق والأسلوب).
- **مسح النص** بتعبئة صفوف الفقاعة بلون خلفيتها (سريع جدًا)، أو عبر خدمة inpainting خارجية (LaMa/IOPaint) للفقاعات المتدرّجة.
- **صفّ عربي** عبر rustybuzz (تشكيل حركي متصل) وfontdue (تنقيط)، مع التفاف نصّي، ملاءمة تلقائية للحجم، محاذاة، وحدود اختيارية.
- **واجهة CLI** ومكتبة قابلة للتضمين، وجسر JNI لتطبيق أندرويد.

## البناء

```bash
cargo build --release
cargo test
```

يتطلب الإصدار 1.75 من Rust على الأقل. لا يحتاج إلى مكتبات نظام إضافية: Tesseract اختياري ويُستدعى كأمر خارجي.

### لأندرويد

```bash
rustup target add aarch64-linux-android armv7-linux-androideabi i686-linux-android x86_64-linux-android
cargo install cargo-ndk
```

ثم (بعد ضبط `ANDROID_NDK_HOME` على إصدار NDK r26 أو أحدث):

```powershell
.\build-android.ps1
```

يبني المكتبة لكل معمارية يستخدمها التطبيق (`arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`) وينسخها إلى
`mihon/app/src/main/jniLibs/<abi>/libmanhwa_translate.so`. الاسم مهم: التطبيق يحمّل `manhwa_translate`
بينما ناتج cargo اسمه `libmanhwa_translator.so`.

## الاستخدام

```bash
# صفحة واحدة
manhwa translate page.png --translator google --target ar

# مجلد صفحات بالتوازي
manhwa translate ./chapter --out ./chapter-ar --jobs 4

# فصل مضغوط؛ تعود النتيجة كـ .cbz
manhwa translate ch01.cbz --translator openai

# معاينة الترجمة دون كتابة صور
manhwa translate page.png --dry-run

# تقرير + قناع الفقاعات
manhwa translate page.png --debug

# فحص الخطوط والمفاتيح والشبكة
manhwa doctor

# كشف الفقاعات فقط (JSON)
manhwa detect page.png --out mask.png
```

الخيارات الكاملة: `manhwa translate --help`.

## الإعداد

انسخ `config.example.toml` إلى `config.toml` (مستثنى من git) ومرّره بـ `--config`، أو استخدم الأعلام مباشرةً:

| القسم | الغرض |
| --- | --- |
| `source_lang` / `target_lang` | `auto`, `ar`, `en`, `ko`, `ja`, `zh`, … |
| `[detect]` | حساسية كشف الفقاعات وحدود المساحة والترتيب |
| `[ocr]` | `backend = none \| tesseract \| http`، اللغات، الثقة الدنيا، التكبير |
| `[translate]` | `backend = none \| google \| deepl \| libre \| openai`، المفاتيح، المصطلحات، الأسلوب |
| `[inpaint]` | `mode = none \| fill \| http` |
| `[render]` | الخط، الحجم، التباعد، اللون، الحدود، المحاذاة |

المفاتيح تُقرأ أيضًا من متغيّرات البيئة: `DEEPL_API_KEY`، `OPENAI_API_KEY`، `OPENAI_BASE_URL`، `OPENAI_MODEL`، `LIBRE_ENDPOINT`، `DOWNLOAD_…` (غير مستخدم)، و`MANHWA_FONT` لمسار الخط.

## الخطوط

الترجمة العربية تحتاج خطًا يغطّي العربية. يُبحث تلقائيًا في خطوط النظام:

```
C:\Windows\Fonts\segoeui.ttf
C:\Windows\Fonts\tahoma.ttf
/system/fonts/NotoNaskhArabic-Regular.ttf
/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf
...
```

أو مرّر `--font path/to/NotoNaskhArabic-Regular.ttf`، أو اضبط `render.font` / `MANHWA_FONT`.

## التكامل مع Mihon

`jni_api.rs` يوفّر دالة واحدة تعمل على أندرويد:

```text
Java_eu_kanade_tachiyomi_data_translate_PageTranslator_nativeTranslate(
    jbyteArray image, jstring linesJson, jstring targetLang, jstring sourceLang,
    jstring translator, jstring fontPath, jfloat fontScale) -> jbyteArray
```

التطبيق (في `mihon/`) يقرأ الصفحة المعروضة، يشغّل ML Kit للقراءة على الجهاز (كوري/صيني/ياباني/لاتيني)، يمرّر النتائج إلى Rust التي تترجم عبر Google وتعيد صفّ النص، ثم يعرض الصورة الناتجة في نافذة كاملة. الوصول: ضغط مطوّل على الصفحة ← «ترجمة».

## ملاحظات وحدود

- كشف الفقاعات يعتمد على أن الفقاعة ورق فاتح ومحدّب؛ الفقاعات الملوّنة أو الشفافة أو المندمجة مع الخلفية قد لا تُكتشف. استخدم `--debug` لرؤية ما اكتُشف.
- `fill` يملأ نطاق الصف داخل الفقاعة بلونها الغالب، وهو الأنسب للويب تون المسطّح؛ الرسوم المتدرّجة تحتاج `http`.
- OCR هو أضعف حلقة في المانجا الملوّنة أو منخفضة الدقة: زيادة `ocr.upscale` و`--debug` تساعد في المعايرة.
- خدمة Google المجانية غير رسمية وقد تتوقف أو تحدّ الطلبات؛ DeepL/OpenAI أكثر ثباتًا لكنهما يحتاجان مفتاحًا.

## الترخيص

MIT.
