"""What an assistant's non-claim looks like, per language.

FaithfulnessMetric honours the judge's ``non_claim`` label (an offer, a
question or request to the user, a pleasantry: "Can I help with anything
else?", "Thank you") only when the sentence matches one of these shapes;
otherwise the sentence is scored as a fact. A pattern here never excludes a
sentence on its own, it only confirms the judge's label.

Sources run on :func:`normalize`-d text through :func:`compile_phrase_patterns`
(``\\b`` becomes a Unicode-aware boundary; zh/ja carry no boundaries).
"""

from __future__ import annotations

from typing import Dict, List

# A sentence that ends with a question mark (Latin, Arabic-script; the CJK
# full-width "？" becomes "?" under NFKC) is addressed to the user.
QUESTION_PATTERN = r"[?؟]\s*$"

NON_CLAIM_PHRASES: Dict[str, List[str]] = {
    "en": [
        # Historical English shapes (unchanged up to 0.8.4).
        r"\?\s*$",
        r"\bi(?:'ll|'d|'m)\b|\b(?:i|we)\s+(?:can|could|will|would|am|are)\b",
        r"\blet me\b|\bfeel free\b|\bhappy to help\b|\bglad to help\b",
        r"\b(?:share|send|tell|give|provide|confirm|let)\s+(?:me|us)\b",
        r"\b(?:share|send|provide|enter|confirm)\s+(?:your|the)\s+"
        r"(?:order\s+id|order\s+number|email|account|card|last\s+4|details?)\b",
        r"\bif you\s+(?:tell|share|send|give|provide)\b",
        r"\bplease\s+(?:share|send|provide|tell|let|confirm|enter)\b",
        r"\b(?:thanks|thank you|you're welcome)\b",
    ],
    "ru": [
        r"\b(?:спасибо|благодарю|благодарим|рад[аы]?\s+помочь|всегда\s+рад[аы]?|обращайтесь|хорошего\s+дня|всего\s+доброго)\b",
        r"\b(?:я|мы)\s+(?:могу|можем|смогу|сможем|буду|будем|готов[аы]?|постараюсь|помогу|поможем|проверю|проверим|уточню|уточним)\b",
        r"\b(?:дайте|сообщите|напишите|пришлите|отправьте|укажите|уточните|расскажите|подскажите)\s+(?:мне|нам|пожалуйста|номер|ваш\w*|свой|свою|свои|адрес|email|почту|детали|подробности)",
        r"\bесли\s+(?:вы\s+)?(?:сообщите|пришлете|укажете|напишете|уточните|дадите|расскажете|у\s+вас\s+(?:есть|возникнут|появятся|остались))",
        r"\bчем\s+(?:еще|ещё)\s+(?:могу|можем)\b|\bдайте\s+знать\b|\bпожалуйста,?\s+(?:сообщите|пришлите|укажите|уточните|напишите)\b",
    ],
    "uk": [
        r"\b(?:дякую|дякуємо|радий\s+допомогти|рада\s+допомогти|звертайтеся|звертайтесь|гарного\s+дня)\b",
        r"\b(?:я|ми)\s+(?:можу|можемо|зможу|зможемо|буду|будемо|готов\w*|допоможу|допоможемо|перевірю|перевіримо|уточню)\b",
        r"\b(?:дайте|повідомте|напишіть|надішліть|вкажіть|уточніть|розкажіть|підкажіть)\s+(?:мені|нам|будь\s+ласка|номер|ваш\w*|свій|свою|свої|адресу|email|пошту|деталі)",
        r"\bякщо\s+(?:ви\s+)?(?:повідомите|надішлете|вкажете|напишете|уточните|у\s+вас\s+(?:є|виникнуть|залишились))",
        r"\bчим\s+(?:ще|іще)\s+(?:можу|можемо)\b|\bдайте\s+знати\b|\bбудь\s+ласка,?\s+(?:повідомте|надішліть|вкажіть|уточніть)\b",
    ],
    "es": [
        r"\b(?:gracias|de\s+nada|con\s+gusto|encantad[oa]\s+de\s+ayudar|un\s+placer|buen\s+día|saludos)\b",
        r"\b(?:puedo|podemos|podría|podríamos|estaré|estaremos|voy\s+a|vamos\s+a|me\s+encantaría)\s+(?:ayudar\w*|revisar\w*|verificar\w*|comprobar\w*|consultar\w*|buscar\w*)",
        r"\b(?:indícame|dime|envíame|compárteme|facilítame|proporcióname|confírmame|indíqueme|dígame|envíeme|proporcióneme|avísame|avíseme)\b",
        r"\b(?:comparte|envía|proporciona|confirma|indica|facilita)\s+(?:tu|su|el)\s+(?:número|correo|email|pedido|cuenta|datos|detalles)",
        r"\bsi\s+(?:me\s+)?(?:indicas|dices|envías|compartes|proporcionas|indica|dice|envía|proporciona|tienes\s+(?:alguna|otra|más)|tiene\s+(?:alguna|otra|más))\b|\bno\s+dudes?\s+en\b|\bpor\s+favor,?\s+(?:comparte|envía|proporciona|indica|confirma|dime|comparta|envíe|proporcione|indique|confirme)\b",
    ],
    "fr": [
        r"\b(?:merci|je\s+vous\s+en\s+prie|avec\s+plaisir|ravie?\s+de\s+(?:vous\s+)?aider|bonne\s+journée|cordialement|de\s+rien)\b",
        r"\b(?:je|nous)\s+(?:peux|pouvons|pourrai|pourrons|pourrais|pourrions|vais|allons|serai|serons|reste|restons)\b",
        r"\b(?:indiquez|communiquez|envoyez|transmettez|confirmez|donnez|précisez|partagez|dites)(?:-|\s+)(?:moi|nous|votre|vos)\b",
        r"\bsi\s+vous\s+(?:me\s+|nous\s+)?(?:indiquez|communiquez|envoyez|transmettez|donnez|précisez|partagez|avez\s+(?:d'autres|des)\s+questions)\b",
        r"\b(?:faites-moi|tenez-moi)\s+savoir\b|\bn'hésitez\s+pas\b|\bs'il\s+vous\s+plaît\b|\bs'il\s+te\s+plaît\b",
    ],
    "pt": [
        r"\b(?:obrigad[oa]|de\s+nada|com\s+prazer|disponha|fico\s+feliz\s+em\s+ajudar|bom\s+dia|à\s+disposição|às\s+ordens)\b",
        r"\b(?:posso|podemos|poderia|poderíamos|vou|vamos|irei)\s+(?:ajudar\w*|verificar\w*|consultar\w*|conferir\w*|checar\w*)|\b(?:eu|nós)\s+(?:posso|podemos|vou|vamos)\b",
        r"\b(?:me\s+)?(?:informe|envie|compartilhe|confirme|forneça|mande)(?:-me|-nos)?\b",
        r"\bse\s+(?:você\s+)?(?:me\s+)?(?:informar|enviar|compartilhar|fornecer|disser|tiver\s+(?:outras|mais|alguma))\b|\bnão\s+hesite\b",
        r"\bpor\s+favor,?\s+(?:informe|envie|compartilhe|confirme|me\s+diga|forneça)\b",
    ],
    "it": [
        r"\b(?:grazie|prego|con\s+piacere|felice\s+di\s+aiutar\w*|buona\s+giornata|cordiali\s+saluti|a\s+disposizione)\b",
        r"\b(?:posso|possiamo|potrei|potremmo|sarò|saremo)\s+(?:aiutar\w*|verificar\w*|controllar\w*|cercar\w*)|\b(?:io|noi)\s+(?:posso|possiamo|potrei|potremmo)\b",
        r"\b(?:indicami|dimmi|inviami|mandami|comunicami|forniscimi|confermami|mi\s+indichi|mi\s+dica|mi\s+invii|mi\s+comunichi|fammi\s+sapere|mi\s+faccia\s+sapere)\b",
        r"\bse\s+(?:mi\s+)?(?:indichi|dici|invii|comunichi|fornisci|indica|dice|invia|comunica|fornisce|hai\s+(?:altre|delle)\s+domande|ha\s+(?:altre|delle)\s+domande)\b",
        r"\bnon\s+esit\w*\b|\bper\s+favore,?\s+(?:indica|invia|conferma|fornisci|dimmi)\b",
    ],
    "de": [
        r"\b(?:danke|vielen\s+dank|gern(?:e|\s+geschehen)|bitte\s+schön|schönen\s+tag|freundliche\s+grüße|viele\s+grüße)\b",
        r"\b(?:ich|wir)\s+(?:kann|können|könnte|könnten|werde|werden|helfe|helfen|prüfe|prüfen|schaue|schauen)\b",
        r"\b(?:teilen|senden|schicken|nennen|geben|bestätigen)\s+sie\s+(?:mir|uns)\b|\b(?:teile|sende|schick|nenne|gib|bestätige)\s+(?:mir|uns)\b",
        r"\blassen\s+sie\s+(?:mich|es\s+mich|uns)\s+wissen\b|\bsag\s+mir\s+bescheid\b|\bgeben\s+sie\s+bescheid\b",
        r"\bwenn\s+sie\s+(?:mir|uns)\s+(?:ihre|die|den|das)\b|\bfalls\s+sie\s+(?:weitere\s+)?fragen\s+haben\b|\bzögern\s+sie\s+nicht\b|\bbitte\s+(?:teilen|senden|schicken|nennen|geben|bestätigen)\b",
    ],
    "pl": [
        r"\b(?:dziękuję|dzięki|dziękujemy|proszę\s+bardzo|chętnie\s+pomogę|miłego\s+dnia|pozdrawiam|nie\s+ma\s+za\s+co)\b",
        r"\b(?:mogę|możemy|mógłbym|mogłabym|moglibyśmy|sprawdzę|sprawdzimy|pomogę|pomożemy)\b",
        r"\b(?:podaj|prześlij|wyślij|potwierdź|napisz|daj)\s+(?:mi|nam|proszę|swój|swoje|numer|adres)\b|\bproszę\s+(?:podać|przesłać|wysłać|potwierdzić|o\s+podanie|o\s+przesłanie)\b",
        r"\bdaj(?:cie)?\s+(?:mi|nam)\s+znać\b|\bproszę\s+dać\s+znać\b",
        r"\bjeśli\s+(?:pan|pani|państwo)?\s*(?:podasz|prześlesz|wyślesz|poda|prześle|wyśle|masz\s+(?:jeszcze\s+)?pytania)\b|\bśmiało\s+pytaj\b|\bw\s+razie\s+pytań\b",
    ],
    "tr": [
        r"\b(?:teşekkür(?:ler|\s+ederim|\s+ederiz)|sağ\s+ol|rica\s+ederim|iyi\s+günler|saygılarımla|memnuniyetle)\b",
        r"\b(?:yardımcı\s+olabilirim|yardımcı\s+olabiliriz|kontrol\s+edebilirim|kontrol\s+edeyim|bakabilirim|bakayım)\b",
        r"\b(?:paylaşır\s+mısınız|gönderir\s+misiniz|iletir\s+misiniz|belirtir\s+misiniz|paylaşabilir\s+misiniz|bana\s+bildirin|haber\s+verin)\b",
        r"\blütfen\s+(?:paylaşın|gönderin|iletin|belirtin|yazın)\b",
        r"\b(?:paylaşırsanız|gönderirseniz|iletirseniz)\b|\bbaşka\s+(?:bir\s+)?(?:sorunuz|konuda)\b|\bçekinmeyin\b",
    ],
    "id": [
        r"\b(?:terima\s+kasih|makasih|sama-sama|sama\s+sama|dengan\s+senang\s+hati|senang\s+membantu|semoga\s+membantu)\b",
        r"\b(?:saya|kami)\s+(?:bisa|dapat|akan|siap)\s+(?:membantu|mengecek|memeriksa|cek)\b|\bada\s+yang\s+bisa\s+(?:saya|kami)\s+bantu\b",
        r"\b(?:silakan|mohon)\s+(?:kirim\w*|bagikan|berikan|konfirmasi\w*|sebutkan|beri\s+tahu|hubungi|informasikan)\b",
        r"\b(?:beri\s+tahu|kabari)\s+(?:saya|kami)\b",
        r"\bjika\s+(?:anda\s+)?(?:mengirim\w*|membagikan|memberikan|ada\s+pertanyaan)\b|\bjangan\s+ragu\b",
    ],
    "vi": [
        r"\b(?:cảm\s+ơn|cám\s+ơn|không\s+có\s+gì|rất\s+vui\s+được\s+(?:giúp|hỗ\s+trợ)|chúc\s+(?:bạn|anh|chị|quý\s+khách)|trân\s+trọng)\b",
        r"\b(?:tôi|chúng\s+tôi|mình|em)\s+(?:có\s+thể|sẽ|xin|sẵn\s+sàng)\s+(?:giúp|hỗ\s+trợ|kiểm\s+tra|tra\s+cứu)\b",
        r"\b(?:vui\s+lòng|xin\s+vui\s+lòng|hãy|làm\s+ơn)\s+(?:cho\s+(?:tôi|chúng\s+tôi|mình|em)\s+biết|gửi|cung\s+cấp|xác\s+nhận|chia\s+sẻ|liên\s+hệ)\b",
        r"\bnếu\s+(?:bạn|anh|chị|quý\s+khách)\s+(?:cung\s+cấp|gửi|cho\s+biết|có\s+(?:thêm\s+)?(?:câu\s+hỏi|thắc\s+mắc))\b|\bđừng\s+ngần\s+ngại\b",
    ],
    "ar": [
        r"(?:شكرا|أشكرك|نشكرك|عفوا|العفو|بكل\s+سرور|يسعدني\s+(?:مساعدتك|خدمتك)|في\s+خدمتك|يوما\s+سعيدا|تحياتي|مع\s+التحية)",
        r"(?:يمكنني|أستطيع|يسعدني|سأقوم\s+ب|سوف\s+أقوم\s+ب|سأتحقق|سأساعدك|يمكننا|نستطيع)",
        r"(?:يرجى|رجاء|من\s+فضلك|لو\s+سمحت)\s+(?:تزويدي|تزويدنا|إرسال|مشاركة|تأكيد|إخباري|ذكر)",
        r"(?:أخبرني|أرسل\s+لي|زودني|شاركني|أعلمني)",
        r"إذا\s+(?:قمت\s+ب|أرسلت|زودتني|شاركت|كان\s+لديك\s+(?:أي\s+)?(?:أسئلة|سؤال|استفسار))|لا\s+تتردد",
    ],
    "fa": [
        r"(?:ممنون|متشکرم|متشکریم|سپاسگزارم|سپاس|مرسی|خواهش\s+می\s?کنم|خوشحال\s+می\s?شوم|روز\s+خوبی|با\s+احترام|در\s+خدمت)",
        r"(?:می\s?توانم|می\s?توانیم|بررسی\s+می\s?کنم|کمک\s+می\s?کنم)",
        r"(?:لطفا|خواهشمندم)\s+.{0,40}?(?:ارسال|بفرستید|اعلام|بگویید|ارائه|تایید|تأیید)",
        r"(?:به\s+من|به\s+ما)\s+(?:بگویید|اطلاع\s+دهید|بفرستید)",
        r"اگر\s+(?:شماره|ایمیل|سوال|سؤال|پرسش)|دریغ\s+نکنید",
    ],
    "ur": [
        r"(?:شکریہ|مہربانی|خوشی\s+ہوگی|آپ\s+کا\s+دن\s+اچھا|خوش\s+آمدید|خدمت\s+میں\s+حاضر)",
        r"(?:میں|ہم)\s+(?:آپ\s+کی\s+)?(?:مدد|چیک|دیکھ)\s+(?:کر\s+)?(?:سکتا|سکتی|سکتے)",
        r"(?:براہ\s+کرم|برائے\s+مہربانی|مہربانی\s+کر\s+کے)\s+.{0,40}?(?:بھیجیں|بتائیں|فراہم\s+کریں|شیئر\s+کریں|تصدیق\s+کریں)",
        r"(?:مجھے|ہمیں)\s+(?:بتائیں|بتایئے|آگاہ\s+کریں)",
        r"اگر\s+آپ\s+(?:کا|کی|کے|اپنا|اپنی)|ہچکچائیں\s+نہیں",
    ],
    "hi": [
        r"(?:धन्यवाद|शुक्रिया|आपका\s+स्वागत\s+है|मदद\s+करके\s+खुशी|आपका\s+दिन\s+शुभ|सादर)",
        r"(?:मैं|हम)\s+(?:आपकी\s+)?(?:मदद|सहायता|जांच|जाँच)\s+कर\s+(?:सकता|सकती|सकते|दूंगा|दूँगा|दूंगी|देंगे)",
        r"(?:कृपया|प्लीज़)\s+.{0,40}?(?:भेजें|बताएं|बताएँ|साझा\s+करें|दें|पुष्टि\s+करें|दीजिए|बताइए|भेजिए)",
        r"(?:मुझे|हमें)\s+(?:बताएं|बताएँ|बताइए|सूचित\s+करें)",
        r"(?:अगर|यदि)\s+आप\s+(?:अपना|अपनी|अपने|मुझे|हमें)|बेझिझक",
    ],
    "bn": [
        r"(?:ধন্যবাদ|স্বাগতম|সাহায্য\s+করতে\s+পেরে\s+খুশি|শুভ\s+দিন|শুভেচ্ছা)",
        r"(?:আমি|আমরা)\s+(?:আপনাকে\s+)?(?:সাহায্য|সহায়তা|যাচাই|চেক)\s+করতে\s+পারি",
        r"(?:অনুগ্রহ\s+করে|দয়া\s+করে|প্লিজ)\s+.{0,40}?(?:পাঠান|জানান|দিন|শেয়ার\s+করুন|নিশ্চিত\s+করুন)",
        r"(?:আমাকে|আমাদের)\s+(?:জানান|জানাবেন)",
        r"যদি\s+আপনি|নির্দ্বিধায়",
    ],
    "zh": [
        r"(?:谢谢|謝謝|感谢|感謝|多谢|多謝|不客气|不客氣|不用谢|不用謝|很高兴|很高興|祝您|此致|乐意为您|樂意為您)",
        r"(?:我|我们|我們)(?:可以|能|将|將|会|會|来|來)(?:为您|帮您|给您|為您|幫您|給您)?(?:查询|查詢|核实|核實|检查|檢查|帮助|幫助|帮忙|幫忙|处理|處理|协助|協助)",
        r"(?:请|請|麻烦|麻煩)(?:您)?(?:提供|发送|發送|告诉|告訴|告知|确认|確認|分享|留下)",
        r"(?:如果|若)(?:您)?(?:提供|告诉|告訴|发送|發送|有(?:任何|其他)?(?:问题|問題|疑问|疑問))",
        r"(?:随时|隨時|欢迎|歡迎)(?:联系|聯繫|咨询|諮詢|告诉|告訴)",
    ],
    "ja": [
        r"(?:ありがとう(?:ございます|ございました)?|どういたしまして|お役に立て(?:て|れば)|よろしくお願い(?:します|いたします)|良い一日を|お気軽に)",
        r"(?:お調べ|確認|お手伝い|サポート|ご案内)(?:いたします|します|できます|いたしましょう|しましょう)",
        r"(?:お知らせ|お教え|ご提供|お送り|ご確認|ご連絡)(?:ください|いただけますか|いただけますでしょうか|願います)",
        r"(?:ご質問|ご不明な点|何か)(?:が)?(?:あれば|ございましたら)",
    ],
    "ko": [
        r"(?:감사합니다|고맙습니다|감사해요|천만에요|도움이\s?되(?:어|셨)|좋은\s?하루|기꺼이)",
        r"(?:제가|저희가)\s?(?:도와|확인해|찾아|안내해)\s?드릴\s?수\s?있|(?:확인해|도와|안내해)\s?드리겠습니다",
        r"(?:알려|보내|공유해|확인해)\s?주(?:세요|시겠어요|시겠습니까|시면)",
        r"(?:궁금한\s?(?:점|것)|문의\s?사항|다른\s?질문)이?\s?(?:있으시면|있으면)|언제든지",
    ],
}
