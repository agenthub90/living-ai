# Living AI

A living, talking digital human for Agent Hub: you see her, speak to her in Hebrew, and she listens, answers in a voice, can be interrupted, and shows pictures and lists on the screen. Her hearing, voice and face run on your own Windows PC; her mind is your Agent Hub bot, so every connector you give that bot works by voice too.

The first character is Noa (נועה). You choose her name when you install. Her face was generated on a computer; she is not a real person.

<div dir="rtl">

## מה זה

דמות חיה שמדברים איתה בעברית, בקול ובתמונה, מהדפדפן או מאפליקציה באנדרואיד. ההקשבה, הקול והציור של הפנים רצים במחשב שלכם. המוח הוא בוט ב-Agent Hub, ולכן כל מחבר שנותנים לו (מייל, יומן, בית חכם) עובד גם בקול. כל שליחה או שינוי מחכים לאישור בנגיעה.

## לפני הכול: בדיקת המחשב

הבדיקה לא מתקינה ולא משנה דבר. היא אומרת אם המחשב מתאים, איך הדמות תרוץ עליו, ונותנת ציון מ-0 עד 100. ב-PowerShell:

</div>

```powershell
& ([scriptblock]::Create((Invoke-RestMethod https://raw.githubusercontent.com/agenthub90/living-ai/main/setup/check.ps1).TrimStart([char]0xFEFF))) -Show
```

<div dir="rtl">

אם הציון 0 ("לא מתאים"), הבדיקה אומרת מה חסר, וההתקנה לא תתחיל על המחשב הזה.

## מה צריך

| | ציור מלא | ציור קל (ניסיוני) |
|---|---|---|
| מה רואים | כל הפנים נוצרות בזמן אמת, בחדות גבוהה | רק הפה נע, על תמונה קבועה |
| כרטיס מסך | NVIDIA RTX עם 12 ג'יגה ומעלה, דרייבר 570 ומעלה | כל כרטיס |
| זיכרון | 16 ג'יגה | 8 ג'יגה |
| דיסק פנוי | 35 ג'יגה | 15 ג'יגה |
| מערכת | Windows 10 22H2 או Windows 11 | אותו דבר |

בנוסף: Agent Hub מותקן, עם מנוי Claude שמחובר אליו.

הציור המלא נמדד על מחשב אחד בלבד (RTX 5090 Laptop): חצי שנייה של עבודה לכל שנייה של תמונה, ותשובה נשמעת כארבע שניות אחרי סוף השאלה, מתוכן כשתיים הן המחשבה של הבוט. על כרטיסים אחרים המספרים עוד לא נמדדו.

## התקנה דרך Agent Hub (הדרך הקלה)

1. מורידים את הקובץ [`template/template.json`](template/template.json) ומייבאים אותו ב-Agent Hub כתבנית של בוט.
2. הבוט שנוצר בודק את המחשב, מוריד את התוכנה מהריפו הזה, מתקין הכול לבד, ומבקש מכם לאשר את ההורדה, להדליק מתג אחד ב-Settings, לאשר את המחבר, ולהקליד קוד בטלפון.

ההתקנה מורידה כ-15 ג'יגה ותופסת כ-26 ג'יגה (בציור הקל: כ-6 ג'יגה בסוף ההתקנה). היא מסתיימת בבדיקה אמיתית: דמות ניסיון מתחברת, רואה אותה זזה ושומעת אותה.

## התקנה ידנית

</div>

```powershell
$z = "$env:TEMP\living-ai.zip"
curl.exe -fsSL -o $z https://github.com/agenthub90/living-ai/archive/refs/heads/main.zip
Expand-Archive $z "$env:LOCALAPPDATA\LivingAI" -Force
Rename-Item "$env:LOCALAPPDATA\LivingAI\living-ai-main" living-ai
powershell -NoProfile -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\LivingAI\living-ai\setup\install.ps1" -Name "נועה"
```

<div dir="rtl">

- `-Name` הוא השם שלה. `-Startup` מעלה אותה כשהמחשב נדלק. `-Light` בוחר בציור הקל.
- אפשר לעצור ולהריץ שוב: ההתקנה ממשיכה מהמקום שבו הייתה. ההתקדמות ב-`data\setup-state.json`, והיומן ב-`logs\setup.log`.
- בסוף נפתח בדפדפן הדף שלה במחשב (`http://127.0.0.1:47901`), ומשם מדברים איתה ומחברים טלפון.
- החיבור לבוט ב-Agent Hub מתואר בהוראות של התבנית (`template/template.json`, השלבים 5 עד 8).

## פרטיות

- הקול, התמונה וההקשבה נוצרים במחשב שלכם. לבוט הולכות רק המילים, ותמונה מהמצלמה רק כשמבקשים ממנה להסתכל.
- שום הקלטה או תמונה לא נשמרת כברירת מחדל.
- השרת מקשיב רק ברשת הביתית, ומכשיר מתחבר רק עם קוד חד-פעמי מהדף שבמחשב.
- בזמן שיחה קולית קבצים ופקודות סגורים בפני הבוט, וכל שליחה או שינוי מחכים לנגיעה במסך.

## הסרה

`scripts\stop.ps1`, אחר כך `wsl --unregister living-ai` (מוחק רק את ה-Linux שלה), ואז מחיקת התיקייה `%LOCALAPPDATA%\LivingAI` וקיצורי הדרך בשולחן העבודה וב-Startup.

## מה מורד ממקורות אחרים

התוכנה כאן היא הקוד בלבד. המודלים מורדים בזמן ההתקנה מהמקור שלהם, כל אחד ברישיון שלו. הרשימה המלאה ב-[NOTICE.md](NOTICE.md). חשוב: הרישיון של משקלי מנוע הציור (SoulX-FlashHead) לא מגדיר שימוש מסחרי, ולכן השימוש הוא אישי.

</div>
