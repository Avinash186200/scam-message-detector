"""Message templates for the synthetic data set.

Every message in this project is synthetic. Templates are written by hand to
mimic common scam patterns seen in India and the legitimate messages they
imitate. Brands, phone numbers and links are placeholders filled in by
``generate.py``: banks and couriers get generic names ("PQR Bank"), phone
numbers are masked ("98XXX-XX417"), and links (scam and official alike) use
the reserved ``.example`` domain, so nothing here points at a real organisation or number.

Each (label, category, language) cell has three templates. ``generate.py``
puts one template from every cell in the test split and the other two in the
train split, so a model is always tested on wording it never saw.

Languages: ``en`` (English), ``hi`` (Hindi in Devanagari), ``hinglish``
(Hindi written in Roman script, mixed with English).
"""

from __future__ import annotations

SCAM = "scam"
LEGIT = "legit"

# (label, category, language, [template, template, template])
TEMPLATES: list[tuple[str, str, str, list[str]]] = [
    # ------------------------------------------------------------------ scams
    (SCAM, "digital_arrest", "en", [
        "This is the Cyber Crime Branch. A parcel in your name with illegal items was seized. "
        "An arrest warrant is issued. Stay on video call and do not tell anyone. Call {phone} now.",
        "Your Aadhaar is linked to a money laundering case. You are under digital arrest. "
        "Transfer {amount} to the verification account for clearance or police will reach your home today.",
        "Notice from the investigation officer: your number is used in a fraud case. To avoid arrest "
        "join the video statement on {link} within 2 hours. Keep this confidential.",
    ]),
    (SCAM, "digital_arrest", "hi", [
        "साइबर क्राइम विभाग: आपके नाम के पार्सल में अवैध सामान मिला है। आपके खिलाफ गिरफ्तारी वारंट जारी है। "
        "तुरंत {phone} पर वीडियो कॉल करें और किसी को न बताएं।",
        "आपका आधार मनी लॉन्ड्रिंग केस से जुड़ा है। आप डिजिटल अरेस्ट में हैं। जांच के लिए {amount} "
        "सत्यापन खाते में भेजें वरना आज पुलिस घर आएगी।",
        "जांच अधिकारी की सूचना: आपका नंबर धोखाधड़ी केस में इस्तेमाल हुआ है। गिरफ्तारी से बचने के लिए "
        "2 घंटे में {link} पर बयान दें। यह बात गोपनीय रखें।",
    ]),
    (SCAM, "digital_arrest", "hinglish", [
        "Cyber crime branch se baat kar rahe hain. Aapke naam ka parcel pakda gaya hai illegal saman ke saath. "
        "Arrest warrant nikla hai, abhi {phone} pe video call karo aur kisi ko mat batana.",
        "Aapka Aadhaar money laundering case me aaya hai. Aap digital arrest me ho. Clearance ke liye "
        "{amount} verification account me transfer karo warna police aaj ghar aayegi.",
        "Investigation officer ka notice: aapka number fraud case me use hua hai. Arrest se bachna hai to "
        "2 ghante me {link} pe statement do. Ye baat confidential rakho.",
    ]),
    (SCAM, "kyc_otp", "en", [
        "Dear customer, your {bank} account will be blocked today due to pending KYC. "
        "Update PAN now: {link}",
        "{bank} alert: KYC expired. Your debit card is suspended. Call our executive on {phone} "
        "and share the OTP received to reactivate.",
        "Hello, I am calling from {bank} support. An OTP was sent to you by mistake for a refund of {amount}. "
        "Please send me the OTP so I can cancel it.",
    ]),
    (SCAM, "kyc_otp", "hi", [
        "प्रिय ग्राहक, KYC लंबित होने के कारण आपका {bank} खाता आज बंद हो जाएगा। "
        "अभी PAN अपडेट करें: {link}",
        "{bank} सूचना: आपकी KYC समाप्त हो गई है, डेबिट कार्ड बंद है। {phone} पर कॉल करें और "
        "आया हुआ OTP बताकर कार्ड चालू करें।",
        "नमस्ते, मैं {bank} सपोर्ट से बोल रहा हूं। {amount} के रिफंड का OTP गलती से आपको गया है। "
        "कृपया वह OTP मुझे भेजें ताकि मैं उसे रद्द कर सकूं।",
    ]),
    (SCAM, "kyc_otp", "hinglish", [
        "Dear customer aapka {bank} account aaj block ho jayega kyunki KYC pending hai. "
        "Abhi PAN update karo: {link}",
        "{bank} alert: KYC expire ho gaya, debit card band hai. {phone} pe call karo aur "
        "jo OTP aaya hai wo batao card chalu karne ke liye.",
        "Hello main {bank} support se bol raha hoon. {amount} refund ka OTP galti se aapko chala gaya. "
        "Please wo OTP mujhe bhej do taki main cancel kar sakun.",
    ]),
    (SCAM, "job_task", "en", [
        "Part time job! Earn {amount} daily by liking videos from home. No experience needed. "
        "Message HR on chat at {phone}.",
        "Congratulations, you are selected for an online task job. Complete 3 prepaid tasks and get "
        "30% commission. Join the task group: {link}",
        "Work from home offer: rate hotels online and earn up to {amount} per day. Deposit a small "
        "registration amount to unlock high paying tasks. Reply YES.",
    ]),
    (SCAM, "job_task", "hi", [
        "पार्ट टाइम नौकरी! घर बैठे वीडियो लाइक करके रोज़ {amount} कमाएं। अनुभव की ज़रूरत नहीं। "
        "HR को {phone} पर मैसेज करें।",
        "बधाई हो, आप ऑनलाइन टास्क जॉब के लिए चुने गए हैं। 3 प्रीपेड टास्क पूरे करें और 30% कमीशन पाएं। "
        "टास्क ग्रुप जॉइन करें: {link}",
        "वर्क फ्रॉम होम ऑफर: होटल को ऑनलाइन रेटिंग दें और रोज़ {amount} तक कमाएं। ज्यादा कमाई वाले टास्क "
        "खोलने के लिए छोटी रजिस्ट्रेशन राशि जमा करें।",
    ]),
    (SCAM, "job_task", "hinglish", [
        "Part time job! Ghar baithe videos like karke roz {amount} kamao. Experience ki zarurat nahi. "
        "HR ko {phone} pe message karo.",
        "Congratulations aap online task job ke liye select hue ho. 3 prepaid task complete karo aur "
        "30% commission pao. Task group join karo: {link}",
        "Work from home offer: hotels ko online rating do aur roz {amount} tak kamao. High paying tasks "
        "unlock karne ke liye chhota registration amount deposit karo.",
    ]),
    (SCAM, "courier_held", "en", [
        "{courier}: your package {tracking} is on hold due to incomplete address. Pay Rs 25 redelivery "
        "fee here {link} within 24 hours or it will be returned.",
        "Customs notice: a parcel addressed to you contains restricted items and is held. Pay clearance "
        "charge of {amount} or call {phone} to avoid legal action.",
        "We tried to deliver your shipment today but failed. Update your details and pay the small fee "
        "at {link} to reschedule. - {courier}",
    ]),
    (SCAM, "courier_held", "hi", [
        "{courier}: अधूरे पते के कारण आपका पैकेज {tracking} रुका हुआ है। 24 घंटे में {link} पर 25 रुपये "
        "री-डिलीवरी शुल्क दें वरना पैकेज वापस हो जाएगा।",
        "कस्टम सूचना: आपके नाम के पार्सल में प्रतिबंधित सामान है और उसे रोका गया है। कानूनी कार्रवाई से "
        "बचने के लिए {amount} क्लीयरेंस शुल्क दें या {phone} पर कॉल करें।",
        "आज आपका शिपमेंट डिलीवर नहीं हो सका। दोबारा डिलीवरी के लिए {link} पर विवरण अपडेट करें और "
        "छोटा शुल्क भरें। - {courier}",
    ]),
    (SCAM, "courier_held", "hinglish", [
        "{courier}: aapka package {tracking} adhure address ki wajah se hold pe hai. 24 ghante me {link} pe "
        "Rs 25 redelivery fee bharo warna return ho jayega.",
        "Customs notice: aapke naam ke parcel me restricted items hain, hold kiya gaya hai. Legal action se "
        "bachne ke liye {amount} clearance charge pay karo ya {phone} pe call karo.",
        "Aaj aapka shipment deliver nahi ho paya. Reschedule ke liye {link} pe details update karo aur "
        "chhoti fee pay karo. - {courier}",
    ]),
    (SCAM, "electricity", "en", [
        "Dear consumer, your electricity connection will be disconnected tonight at 9:30 pm because "
        "your previous month bill was not updated. Call electricity officer {phone} immediately.",
        "{power_co}: power supply to your meter will be cut today. Pay pending {amount} at {link} "
        "to avoid disconnection.",
        "Electricity bill unpaid. To stop disconnection download the bill update app from {link} "
        "and enter your card details.",
    ]),
    (SCAM, "electricity", "hi", [
        "प्रिय उपभोक्ता, पिछले महीने का बिल अपडेट नहीं होने से आज रात 9:30 बजे आपकी बिजली काट दी जाएगी। "
        "तुरंत बिजली अधिकारी को {phone} पर कॉल करें।",
        "{power_co}: आपके मीटर की बिजली आज काटी जाएगी। कनेक्शन बचाने के लिए {link} पर बकाया {amount} भरें।",
        "बिजली बिल बकाया है। कनेक्शन कटने से रोकने के लिए {link} से बिल अपडेट ऐप डाउनलोड करें और "
        "कार्ड की जानकारी डालें।",
    ]),
    (SCAM, "electricity", "hinglish", [
        "Dear consumer aaj raat 9:30 baje aapki bijli kaat di jayegi kyunki pichhle mahine ka bill update "
        "nahi hua. Turant electricity officer ko {phone} pe call karo.",
        "{power_co}: aapke meter ki light aaj kati jayegi. Disconnection se bachne ke liye {link} pe "
        "pending {amount} pay karo.",
        "Bijli bill pending hai. Connection katne se rokna hai to {link} se bill update app download karo "
        "aur card details daalo.",
    ]),
    (SCAM, "upi_collect", "en", [
        "You have received a payment of {amount}. Scan this QR code and enter your UPI PIN to receive "
        "the money in your account.",
        "Buyer here for your online sale listing. I sent a collect request of {amount}, please approve it with "
        "your PIN so the advance comes to you.",
        "Cashback of {amount} is waiting. Accept the request from {upi} and enter PIN to credit it now.",
    ]),
    (SCAM, "upi_collect", "hi", [
        "आपको {amount} का भुगतान मिला है। पैसे अपने खाते में पाने के लिए यह QR कोड स्कैन करें और UPI PIN डालें।",
        "मैं आपके विज्ञापन वाला खरीदार हूं। मैंने {amount} की कलेक्ट रिक्वेस्ट भेजी है, एडवांस पाने के लिए "
        "PIN डालकर मंज़ूर करें।",
        "{amount} का कैशबैक इंतज़ार कर रहा है। {upi} की रिक्वेस्ट स्वीकार करें और PIN डालकर अभी पाएं।",
    ]),
    (SCAM, "upi_collect", "hinglish", [
        "Aapko {amount} ka payment aaya hai. Paise account me lene ke liye ye QR code scan karo aur "
        "UPI PIN daalo.",
        "Main aapke ad wala buyer hoon. Maine {amount} ki collect request bheji hai, advance lene ke liye "
        "PIN daal ke approve karo.",
        "{amount} ka cashback wait kar raha hai. {upi} ki request accept karo aur PIN daal ke abhi credit karo.",
    ]),
    (SCAM, "loan_app", "en", [
        "Instant loan of {amount} approved in 5 minutes! No credit check, no documents. Install the app: {link}",
        "Final warning: your loan is overdue. Pay {amount} today or we will send your photos to all your "
        "contacts and call your family.",
        "Pre-approved personal loan {amount} at 0% interest. Pay processing fee of Rs 1,499 at {link} to "
        "release the money.",
    ]),
    (SCAM, "loan_app", "hi", [
        "5 मिनट में {amount} का तुरंत लोन मंज़ूर! कोई क्रेडिट जांच नहीं, कोई कागज़ नहीं। ऐप इंस्टॉल करें: {link}",
        "आखिरी चेतावनी: आपका लोन बकाया है। आज {amount} भरें वरना आपकी फोटो सभी कॉन्टैक्ट्स को भेज देंगे "
        "और परिवार को कॉल करेंगे।",
        "0% ब्याज पर {amount} का प्री-अप्रूव्ड लोन। पैसे पाने के लिए {link} पर 1,499 रुपये प्रोसेसिंग फीस भरें।",
    ]),
    (SCAM, "loan_app", "hinglish", [
        "5 minute me {amount} ka instant loan approve! No credit check, no documents. App install karo: {link}",
        "Last warning: aapka loan overdue hai. Aaj {amount} pay karo warna aapki photos saare contacts ko "
        "bhej denge aur family ko call karenge.",
        "0% interest pe {amount} ka pre-approved loan. Paisa release karne ke liye {link} pe Rs 1,499 "
        "processing fee bharo.",
    ]),
    (SCAM, "lottery", "en", [
        "Congratulations! Your mobile number won {amount} in the international lucky draw. To claim, pay "
        "tax of Rs 4,500 and send your bank details to {phone}.",
        "TV quiz lottery winner! You have won {amount} and a car. Call our manager on {phone} to "
        "get your prize.",
        "You are the lucky winner of our anniversary contest. Claim your gift worth {amount} at {link} "
        "before midnight.",
    ]),
    (SCAM, "lottery", "hi", [
        "बधाई हो! आपके मोबाइल नंबर ने अंतरराष्ट्रीय लकी ड्रॉ में {amount} जीते हैं। इनाम पाने के लिए 4,500 रुपये "
        "टैक्स भरें और बैंक विवरण {phone} पर भेजें।",
        "टीवी क्विज़ लॉटरी विजेता! आपने {amount} और एक कार जीती है। इनाम पाने के लिए मैनेजर को {phone} पर कॉल करें।",
        "आप हमारी सालगिरह प्रतियोगिता के भाग्यशाली विजेता हैं। आधी रात से पहले {link} पर {amount} का "
        "उपहार लें।",
    ]),
    (SCAM, "lottery", "hinglish", [
        "Congratulations! Aapke mobile number ne international lucky draw me {amount} jeete hain. Claim ke "
        "liye Rs 4,500 tax bharo aur bank details {phone} pe bhejo.",
        "TV quiz lottery winner! Aapne {amount} aur ek car jeeti hai. Prize lene ke liye manager ko call "
        "karo {phone}.",
        "Aap hamare anniversary contest ke lucky winner ho. Midnight se pehle {link} pe {amount} ka gift "
        "claim karo.",
    ]),
    # -------------------------------------------------------- legitimate look-alikes
    (LEGIT, "bank_otp", "en", [
        "{otp} is your OTP for a transaction of {amount} at an online store on your {bank} card {last4}. "
        "Valid for 10 minutes. Do not share it with anyone. -{bank}",
        "Use OTP {otp} to log in to {bank} net banking. {bank} never asks for your OTP, PIN or password "
        "on call or SMS.",
        "Your OTP to verify your new mobile number with {bank} is {otp}. If you did not request this, "
        "ignore this message.",
    ]),
    (LEGIT, "bank_otp", "hi", [
        "{bank} कार्ड {last4} पर {amount} के लेनदेन के लिए आपका OTP {otp} है। 10 मिनट तक मान्य। "
        "इसे किसी से साझा न करें। -{bank}",
        "{bank} नेट बैंकिंग में लॉगिन के लिए OTP {otp} का उपयोग करें। {bank} कभी भी कॉल या SMS पर OTP, "
        "PIN या पासवर्ड नहीं मांगता।",
        "{bank} में नया मोबाइल नंबर सत्यापित करने के लिए आपका OTP {otp} है। अगर आपने यह नहीं मांगा तो "
        "इस संदेश को अनदेखा करें।",
    ]),
    (LEGIT, "bank_otp", "hinglish", [
        "{otp} aapka OTP hai {bank} card {last4} pe {amount} ke transaction ke liye. 10 minute valid. "
        "Kisi ko share mat karo. -{bank}",
        "{bank} net banking login ke liye OTP {otp} use karein. {bank} kabhi call ya SMS pe OTP, PIN ya "
        "password nahi maangta.",
        "{bank} me naya mobile number verify karne ka OTP {otp} hai. Agar aapne request nahi kiya to "
        "ignore karein.",
    ]),
    (LEGIT, "txn_alert", "en", [
        "{amount} debited from your {bank} account {last4} on {date} towards UPI ref {ref}. Not you? "
        "Call {bank} customer care on {phone}.",
        "Your {bank} account {last4} is credited with {amount} on {date}. Available balance updated.",
        "EMI of {amount} for your home loan has been debited from account {last4}. Thank you for banking "
        "with {bank}.",
    ]),
    (LEGIT, "txn_alert", "hi", [
        "आपके {bank} खाते {last4} से {date} को UPI संदर्भ {ref} के लिए {amount} डेबिट हुए। आपने नहीं किया? "
        "{bank} कस्टमर केयर को {phone} पर कॉल करें।",
        "आपके {bank} खाते {last4} में {date} को {amount} जमा हुए। उपलब्ध शेष अपडेट हो गया है।",
        "आपके होम लोन की {amount} की EMI खाते {last4} से कट गई है। {bank} के साथ बैंकिंग के लिए धन्यवाद।",
    ]),
    (LEGIT, "txn_alert", "hinglish", [
        "Aapke {bank} account {last4} se {date} ko UPI ref {ref} ke liye {amount} debit hue. Aapne nahi kiya? "
        "{bank} customer care ko {phone} pe call karein.",
        "Aapke {bank} account {last4} me {date} ko {amount} credit hue. Balance update ho gaya hai.",
        "Home loan ki {amount} EMI account {last4} se debit ho gayi hai. {bank} ke saath banking ke liye "
        "dhanyavaad.",
    ]),
    (LEGIT, "delivery_update", "en", [
        "{courier}: your order {tracking} is out for delivery today, track at {courier_link}. Share OTP {otp} with the delivery "
        "agent only at the time of delivery. Agent: {phone}",
        "Your parcel {tracking} has been shipped and will arrive by {date}. Track it at {courier_link}",
        "{courier}: we could not deliver {tracking} today as the address was locked. We will try again "
        "tomorrow. No payment is needed.",
    ]),
    (LEGIT, "delivery_update", "hi", [
        "{courier}: आपका ऑर्डर {tracking} आज डिलीवरी के लिए निकला है, {courier_link} पर ट्रैक करें। OTP {otp} केवल डिलीवरी के समय "
        "डिलीवरी एजेंट को बताएं। एजेंट का नंबर {phone} है।",
        "आपका पार्सल {tracking} भेज दिया गया है और {date} तक पहुंचेगा। {courier_link} पर ट्रैक करें।",
        "{courier}: पता बंद होने के कारण {tracking} आज डिलीवर नहीं हो सका। हम कल फिर कोशिश करेंगे। "
        "कोई भुगतान ज़रूरी नहीं है।",
    ]),
    (LEGIT, "delivery_update", "hinglish", [
        "{courier}: aapka order {tracking} aaj out for delivery hai, {courier_link} pe track karo. OTP {otp} sirf delivery ke time "
        "delivery agent ko batana. Agent ka number {phone} hai.",
        "Aapka parcel {tracking} ship ho gaya hai aur {date} tak pahunchega. {courier_link} pe track karein.",
        "{courier}: address band hone ki wajah se {tracking} aaj deliver nahi hua. Kal fir try karenge. "
        "Koi payment nahi chahiye.",
    ]),
    (LEGIT, "bill_reminder", "en", [
        "{power_co}: your electricity bill of {amount} for consumer no. {ref} is due on {date}. Pay "
        "at {power_link} or the office counter.",
        "Payment of {amount} received for your electricity account {ref}. Thank you. - {power_co}",
        "Planned maintenance: power supply in your area will be off from 10 am to 2 pm on {date}. "
        "Regret the inconvenience. - {power_co}",
    ]),
    (LEGIT, "bill_reminder", "hi", [
        "{power_co}: उपभोक्ता संख्या {ref} का {amount} का बिजली बिल {date} तक देय है। {power_link} या "
        "कार्यालय काउंटर पर भुगतान करें।",
        "आपके बिजली खाते {ref} के लिए {amount} का भुगतान मिल गया है। धन्यवाद। - {power_co}",
        "नियोजित रखरखाव: {date} को सुबह 10 से दोपहर 2 बजे तक आपके क्षेत्र में बिजली बंद रहेगी। "
        "असुविधा के लिए खेद है। - {power_co}",
    ]),
    (LEGIT, "bill_reminder", "hinglish", [
        "{power_co}: consumer no. {ref} ka {amount} ka bijli bill {date} tak due hai. {power_link} ya "
        "office counter pe payment karein.",
        "Aapke electricity account {ref} ke liye {amount} ka payment mil gaya hai. Dhanyavaad. - {power_co}",
        "Planned maintenance: {date} ko subah 10 se dopahar 2 baje tak aapke area me bijli band rahegi. "
        "Asuvidha ke liye khed hai. - {power_co}",
    ]),
    (LEGIT, "job_genuine", "en", [
        "Hi, thanks for applying for the data analyst role at {company}. Your interview is on {date} at "
        "11 am at our office. Please bring your ID proof.",
        "{company} HR: your offer letter has been sent to your registered email and is on {company_link}. Please read it and reply "
        "with your joining date.",
        "Reminder: your online assessment for the support engineer role at {company} closes on {date}. "
        "There is no fee for the assessment.",
    ]),
    (LEGIT, "job_genuine", "hi", [
        "नमस्ते, {company} में डेटा एनालिस्ट पद के लिए आवेदन करने का धन्यवाद। आपका इंटरव्यू {date} को सुबह "
        "11 बजे हमारे ऑफिस में है। पहचान पत्र साथ लाएं।",
        "{company} HR: आपका ऑफर लेटर आपके रजिस्टर्ड ईमेल और {company_link} पर भेज दिया गया है। कृपया पढ़कर जॉइनिंग की तारीख बताएं।",
        "याद दिलाना: {company} में सपोर्ट इंजीनियर पद का ऑनलाइन टेस्ट {date} को बंद होगा। टेस्ट की कोई फीस नहीं है।",
    ]),
    (LEGIT, "job_genuine", "hinglish", [
        "Hi, {company} me data analyst role ke liye apply karne ka thanks. Aapka interview {date} ko subah "
        "11 baje office me hai. ID proof saath laana.",
        "{company} HR: aapka offer letter registered email aur {company_link} pe bhej diya hai. Please padh ke joining date "
        "reply karo.",
        "Reminder: {company} me support engineer role ka online assessment {date} ko close hoga. "
        "Assessment ki koi fee nahi hai.",
    ]),
    (LEGIT, "upi_credit", "en", [
        "Received {amount} from {upi} in your {bank} account via UPI. No action is needed to receive money.",
        "Your refund of {amount} for order {tracking} has been processed to your original payment method. "
        "It may take 5-7 days. Details: {bank_link}",
        "You sent {amount} to {upi}. UPI ref {ref}. If this was not you, call {bank} on {phone} immediately.",
    ]),
    (LEGIT, "upi_credit", "hi", [
        "UPI से {upi} से आपके {bank} खाते में {amount} प्राप्त हुए। पैसे पाने के लिए कुछ करने की ज़रूरत नहीं।",
        "ऑर्डर {tracking} का {amount} का रिफंड आपके मूल भुगतान माध्यम में भेज दिया गया है। इसमें 5-7 दिन लग सकते हैं। विवरण: {bank_link}",
        "आपने {upi} को {amount} भेजे। UPI संदर्भ {ref}। अगर यह आपने नहीं किया तो तुरंत {bank} को {phone} पर कॉल करें।",
    ]),
    (LEGIT, "upi_credit", "hinglish", [
        "UPI se {upi} se aapke {bank} account me {amount} receive hue. Paise lene ke liye kuch karne ki "
        "zarurat nahi.",
        "Order {tracking} ka {amount} refund aapke original payment method me process ho gaya hai. 5-7 din "
        "lag sakte hain. Details: {bank_link}",
        "Aapne {upi} ko {amount} bheje. UPI ref {ref}. Agar ye aapne nahi kiya to turant {bank} ko {phone} pe call karo.",
    ]),
    (LEGIT, "fraud_advisory", "en", [
        "Beware of fraud calls claiming digital arrest. Police never arrest anyone on a video call. "
        "Report cyber fraud by calling 1930. - {bank}",
        "{bank} never asks you to share your OTP, PIN or card details. Do not click unknown links. "
        "Report fraud at cybercrime.gov.in",
        "Safety tip: you never need to enter your UPI PIN to receive money. Stay alert, stay safe. - {bank}",
    ]),
    (LEGIT, "fraud_advisory", "hi", [
        "डिजिटल अरेस्ट का दावा करने वाले फर्जी कॉल से सावधान रहें। पुलिस कभी वीडियो कॉल पर गिरफ्तार नहीं करती। "
        "साइबर धोखाधड़ी की शिकायत 1930 पर करें। - {bank}",
        "{bank} कभी भी आपका OTP, PIN या कार्ड विवरण नहीं मांगता। अनजान लिंक पर क्लिक न करें। "
        "शिकायत cybercrime.gov.in पर करें।",
        "सुरक्षा सलाह: पैसे पाने के लिए कभी UPI PIN डालने की ज़रूरत नहीं होती। सतर्क रहें, सुरक्षित रहें। - {bank}",
    ]),
    (LEGIT, "fraud_advisory", "hinglish", [
        "Digital arrest wale fake calls se saavdhan rahein. Police kabhi video call pe arrest nahi karti. "
        "Cyber fraud ki complaint 1930 pe karein. - {bank}",
        "{bank} kabhi aapka OTP, PIN ya card details nahi maangta. Unknown link pe click na karein. "
        "Complaint cybercrime.gov.in pe karein.",
        "Safety tip: paise receive karne ke liye kabhi UPI PIN daalne ki zarurat nahi hoti. Alert rahein, "
        "safe rahein. - {bank}",
    ]),
    (LEGIT, "personal", "en", [
        "Reached home safely. Will call you after dinner.",
        "Can you send me {amount} for the electricity bill? I will return it on Sunday.",
        "Meeting moved to {date}, 4 pm. Please bring the documents we discussed.",
    ]),
    (LEGIT, "personal", "hi", [
        "घर सुरक्षित पहुंच गया। खाने के बाद फोन करूंगा।",
        "बिजली बिल के लिए {amount} भेज सकते हो? रविवार को लौटा दूंगा।",
        "मीटिंग {date} को शाम 4 बजे हो गई है। जिन कागज़ों की बात हुई थी वो ले आना।",
    ]),
    (LEGIT, "personal", "hinglish", [
        "Ghar safely pahunch gaya. Dinner ke baad call karta hoon.",
        "Bijli bill ke liye {amount} bhej sakte ho? Sunday ko lauta dunga.",
        "Meeting {date} ko shaam 4 baje shift ho gayi. Jo documents discuss kiye the wo le aana.",
    ]),
    (LEGIT, "promo", "en", [
        "Big sale this weekend at {company}! Flat 20% off on electronics. Shop at {company_link} "
        "T&C apply. Reply STOP to opt out.",
        "Congratulations! You have earned 250 reward points on your {bank} credit card. Redeem them in "
        "the app before {date}.",
        "Recharge now and get 2 GB extra data free for 28 days. Offer valid till {date}. T&C apply.",
    ]),
    (LEGIT, "promo", "hi", [
        "इस वीकेंड {company} में बड़ी सेल! इलेक्ट्रॉनिक्स पर 20% की छूट। {company_link} पर खरीदें। "
        "शर्तें लागू। बंद करने के लिए STOP भेजें।",
        "बधाई हो! आपके {bank} क्रेडिट कार्ड पर 250 रिवॉर्ड पॉइंट मिले हैं। {date} से पहले ऐप में भुनाएं।",
        "अभी रिचार्ज करें और 28 दिन तक 2 GB अतिरिक्त डेटा मुफ्त पाएं। ऑफर {date} तक मान्य। शर्तें लागू।",
    ]),
    (LEGIT, "promo", "hinglish", [
        "Is weekend {company} me big sale! Electronics pe flat 20% off. {company_link} pe shop karein. "
        "T&C apply. Band karne ke liye STOP bhejein.",
        "Congratulations! Aapke {bank} credit card pe 250 reward points mile hain. {date} se pehle app me "
        "redeem karein.",
        "Abhi recharge karo aur 28 din tak 2 GB extra data free pao. Offer {date} tak valid. T&C apply.",
    ]),
]

LANGUAGES = ("en", "hi", "hinglish")
