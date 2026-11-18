"""High-frequency function words for each supported language.

Used to pick a language within a script (:func:`detect_language`) and as the
stop-word lists of AnswerPrecisionMetric. Lists are normalised with
:func:`eval_lib.languages.text.normalize` at import, so they compare directly
with normalised tokens (ё→е, Arabic letter variants folded, casefolded).

Chinese and Japanese lists hold single characters because those texts are
tokenised per character.
"""

from __future__ import annotations

from typing import Dict, FrozenSet

from eval_lib.languages.text import normalize

_RAW: Dict[str, str] = {
    "en": """
        the a an and or but if then else to of in on for with as by at from that this it
        is are was were be been being have has had do does did not no you your we our they
        their he she his her its i me my will would can could should there here what which
        who when where how all any some so than too very just about into over after before
        up out these those also only more most other such them him us am may might must
    """,
    "zh": """
        的 了 是 在 和 与 及 或 也 都 就 而 但 又 把 被 让 给 对 从 向 到 于 以 为 之 其 这 那
        你 我 他 她 它 们 有 没 不 吗 呢 吧 啊 着 过 很 还 更 最 个 些 么 会 能 要 可 将 并 等
        地 得 所 這 那 們 個 為 與 過 還 會 嗎 對 從 於 將 並
    """,
    "hi": """
        के का की है में और से को पर यह वह एक हैं था थी थे भी तो ही कि जो कर किया करने करते
        होता होती होते हो गया गई गए लिए साथ नहीं कुछ सब आप हम मैं तुम उन उस इस ये वे जब तक
        बाद पहले या लेकिन अगर क्या कौन कहाँ कैसे क्यों अपना अपनी अपने रहा रही रहे
    """,
    "es": """
        de la que el en y a los del se las por un para con no una su al lo como más pero sus
        le ya o este sí porque esta entre cuando muy sin sobre también me hasta hay donde
        quien desde todo nos durante todos uno les ni contra otros ese eso ante ellos e esto
        mí antes algunos qué unos yo otro otras otra él tanto esa estos mucho quienes nada
        muchos cual poco ella estar estas algunas algo nosotros mi mis tú te ti tu tus ellas
        usted ustedes es son fue ser está están era tiene tienen puede pueden
    """,
    "fr": """
        le la les de des du un une et en à au aux ce ces cet cette il ils elle elles on nous
        vous je tu me te se lui leur leurs mon ma mes ton ta tes son sa ses notre nos votre
        vos qui que quoi dont où ne pas plus pour par sur dans avec sans sous mais ou donc
        ni car est sont était être avoir a ont été fait très aussi comme si y
    """,
    "ar": """
        في من على إلى عن مع هذا هذه ذلك تلك التي الذي الذين هو هي هم أنا نحن أنت أنتم كان
        كانت يكون لا لم لن ما ماذا متى أين كيف هل أو و ثم أن إن كل بعض قد لقد عند بين بعد
        قبل حتى إذا لكن غير أي أيضا فقط كما لها له لهم بها به منها منه عليه عليها فيه فيها
        هناك هنا
    """,
    "bn": """
        এবং ও এই সেই একটি এক যে যা কি কী না নয় আর বা কিন্তু যদি তবে তাই জন্য থেকে দিয়ে
        সঙ্গে সাথে মধ্যে উপর পরে আগে করে করা করেন হয় হবে হয়েছে ছিল আছে আমি আমরা তুমি আপনি
        তারা সে তিনি তার তাদের আমার আপনার এটা ওটা এখানে সেখানে কোন কেন কখন কোথায় কিভাবে
        শুধু খুব আরও
    """,
    "pt": """
        de a o que e do da em um para é com não uma os no se na por mais as dos como mas foi
        ao ele das tem à seu sua ou ser quando muito há nos já está eu também só pelo pela
        até isso ela entre era depois sem mesmo aos ter seus quem nas me esse eles estão você
        tinha foram essa num nem suas meu às minha têm numa pelos elas havia seja qual será
        nós tenho lhe deles essas esses pelas este fosse dele tu te vocês vos lhes meus
        minhas teu tua nosso nossa nossos nossas dela delas esta estes estas aquele aquela
        isto aquilo são pode podem
    """,
    "ru": """
        и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
        только ее мне было вот от меня еще нет о из ему теперь когда даже ну ли если уже
        или ни быть был него до вас нибудь уж вам ведь там потом себя ничего ей может они
        тут где есть надо ней для мы тебя их чем была сам чтоб без чего раз тоже себе под
        будет ж тогда кто этот того потому этого какой ним здесь этом один мой тем чтобы
        нее сейчас были куда зачем всех можно при об другой хоть после над больше тот через
        эти нас про всего них какая много три эту моя свою этой перед им более всегда всю
        между это эта является также
    """,
    "ur": """
        کے کی کا میں سے پر اور ہے ہیں تھا تھی تھے کو نے یہ وہ جو کہ بھی تو ہی ایک کیا کر
        کرنا کرتے ہو ہوں ہوا گیا گی جا رہا رہی رہے لیے لئے ساتھ اگر لیکن یا نہیں کچھ سب آپ
        ہم تم ان اس جب تک بعد پہلے
    """,
    "id": """
        yang dan di ke dari ini itu untuk dengan pada adalah dalam tidak akan juga atau ada
        oleh saya kami kita anda mereka ia dia bisa dapat sudah telah belum harus lebih
        sangat karena jika kalau maka agar supaya tetapi namun bahwa seperti hanya saja pun
        lagi masih para sebagai antara setelah sebelum sampai hingga apa siapa mana
        bagaimana kapan mengapa ya tersebut
    """,
    "de": """
        der die das den dem des ein eine einer eines einem einen und oder aber nicht kein
        keine ist sind war waren sein bin bist hat haben hatte wird werden wurde kann können
        muss müssen soll sollen ich du er sie es wir ihr mich mir dich dir sich uns euch ihm
        ihn ihnen mein meine dein deine unser unsere zu von mit bei nach aus für auf an im
        am um über unter durch gegen ohne bis dass wenn als wie auch noch nur schon sehr so
        da hier dort was wer wo dies diese dieser dieses
    """,
    "ja": """
        の に は を た が で て と し も な か へ や だ ず ば ね よ
        です ます これ それ あれ この その あの ある いる する こと もの ため よう から まで
        より など ない
    """,
    "tr": """
        ve bir bu da de ile için çok daha gibi ama ancak fakat veya ya ki ne mi mı mu mü o
        şu ben sen biz siz onlar benim senin onun bizim sizin bana sana ona her hiç kadar
        sonra önce olarak olan oldu olur var yok değil ise eğer çünkü hem en göre kendi
        ayrıca şey bunu bunun şimdi zaten
    """,
    "ko": """
        이 그 저 것 수 등 및 또는 그리고 하지만 그러나 또 더 잘 안 못 제 저는 우리 당신
        그것 이것 저것 여기 거기 무엇 어디 언제 왜 어떻게 있습니다 합니다 입니다 없습니다
        있다 없다 하다 되다 때 중 위해 대한 통해
    """,
    "vi": """
        và của là có các những được trong cho không một người này với để đã khi thì sẽ từ
        ra đến cũng như nhưng hay hoặc nếu vì nên tôi bạn chúng ta họ anh chị em nó đó đây
        rất lại theo trên dưới sau trước về bị bởi mà vẫn còn đang hơn nhiều ít cái việc
    """,
    "it": """
        il lo la i gli le un uno una di a da in con su per tra fra e o ma se che non è sono
        era essere ha hanno ho avere come anche più molto questo questa questi queste quello
        quella del della dei delle al alla ai alle nel nella nei nelle sul sulla mi ti si ci
        vi ne io tu lui lei noi voi loro mio mia tuo tua suo sua nostro vostro dove quando
        chi cosa perché quindi poi già
    """,
    "fa": """
        و در به از که این آن را با است بود برای تا هم یا اما اگر چه چون نه هر همه یک دیگر
        ما شما او آنها من تو خود ها های می نمی شود شد کرد کند باشد بر نیز پس بی پیش بعد
        روی زیر بین آیا کجا چرا چگونه وقتی همین همان
    """,
    "pl": """
        i w z na do nie się to że jest są był była było o a ale lub albo czy jak co jego jej
        ich ten ta te tego tej tym tak już od po dla przez przy za pod nad przed bez też
        tylko jeszcze bardzo może można być jestem jesteś mam ma mają ja ty on ona ono my wy
        oni one mnie mi cię ci go mu nas was nim niej sobie który która które którzy gdy
        kiedy gdzie więc oraz także
    """,
    "uk": """
        і й та в у на з із зі до від за по не що це як але або чи а же то так вже ще тільки
        також є був була було були бути буде я ти він вона воно ми ви вони мене мені тебе
        тобі його її йому їй нас вам їх їм цей ця ці цього цієї тому тут там де коли якщо
        щоб бо для при про через після перед між над під без може можна треба свій своє
        своя свої який яка яке які хто
    """,
}


def _build(raw: str) -> FrozenSet[str]:
    # normalize() may split a word (e.g. a ZWNJ becomes a space), so split again.
    return frozenset(tok for word in raw.split() for tok in normalize(word).split())


STOPWORDS: Dict[str, FrozenSet[str]] = {lang: _build(raw) for lang, raw in _RAW.items()}
