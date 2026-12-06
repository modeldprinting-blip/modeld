MODEL D v5.2 — ПОСТАВУВАЊЕ (околу 15 минути)

1) BACKEND (GitHub репото што го гледа Railway)
   Замени ги: main.py, cad_engine.py, Dockerfile, requirements.txt   (имињата мора да се точно такви)
   Railway -> Variables:
     GROQ_API_KEY, TRIPO_API_KEY      задолжително
     PORT=8000
     DATA_DIR=/data                   + Railway Volume закачен на /data (инаку се бришат нарачките)
     MAX_PER_DAY=60                   дневен лимит на генерирања (штити кредити)
     TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID   опционално: порака на Telegram за секоја нова нарачка
     ADMIN_TOKEN=долга-тајна          опционално: за /api/learning?token=...
   Откако ќе заврши градењето отвори:  https://modeld-production.up.railway.app/api/health
   Треба: "slicer_found": true, "xvfb_found": true. Ако е false, прати ми го JSON-от.

2) ФРОНТЕНД (Vercel репото)
   Стави: index.html, site-config.js, privacy.html, terms.html  (во истата папка)
   Избриши ги старите sketch-upload.js (сега е вграден) и admin.html/feedback.html ако не ти требаат.
   Отвори site-config.js и пополни ги податоците во [загради] (фирма, адреса, email, телефон, рокови).
   Политиката и условите се шаблон: дај ги на преглед на адвокат пред јавно објавување.

3) ТЕСТ
   Напиши во чатот:  Куче што седи, висина 12 см, за декор
   Очекувано: прогрес со 5 чекори, модел со портокалови потпори, грам/време од слајсерот,
   проверки (сите со ✓), цена. Ако слајсерот не успее, пишува точна причина.

ЛОКАЛНО: uvicorn main:app --port 8000, па index.html?api=http://localhost:8000

ТОЧНИ МОДЕЛИ (v5.2)
   Тест:  Кутија за шрафови 120 x 80 x 40 mm со 4 прегради, ѕид 2 mm
   Очекувано: Генератор = "Прецизен CAD", проверка "Точни димензии" ✓ (отстапување под 0.5 mm).
   CAD_MAX_FIXES=3   (опционално) колку пати AI сам ја поправа CAD скриптата
