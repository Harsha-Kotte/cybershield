"""Writes data/raw/scam_messages.csv (hand-written pilot dataset).

Columns: text, label (1 = scam, 0 = legitimate), category, language.
Run from the project root:  python scripts/make_scam_dataset.py
"""
import csv
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "scam_messages.csv"

# (text, label, category, language)
ROWS = [
    # ---------- digital arrest ----------
    ("This is Inspector Sharma from CBI Cyber Cell. A parcel in your name contains illegal drugs. You are under digital arrest. Stay on this video call and do not inform anyone.", 1, "digital_arrest", "en"),
    ("Your Aadhaar is linked to a money laundering case. An arrest warrant is issued. Pay a verification deposit immediately to avoid arrest.", 1, "digital_arrest", "en"),
    ("Customs department: a package booked with your number has been seized. Join the video call now or police will reach your home.", 1, "digital_arrest", "en"),
    ("TRAI notice: your mobile number will be disconnected in 2 hours due to illegal activity. Press 1 to speak to a cyber crime officer.", 1, "digital_arrest", "en"),
    ("Narcotics Control Bureau has registered a case against you. Do not disconnect the video call or tell your family. Transfer funds to the RBI safe account for verification.", 1, "digital_arrest", "en"),
    ("You are being investigated by Mumbai Police for fraudulent SIM usage. Cooperate on video call, otherwise you will be arrested today.", 1, "digital_arrest", "en"),
    ("Supreme Court notice: your bank account is under investigation. Move your savings to the secure government account to prove your innocence.", 1, "digital_arrest", "en"),
    ("Officer Rao from Enforcement Directorate. Your PAN is used in a hawala case. Stay on camera until verification is complete.", 1, "digital_arrest", "en"),
    ("Aapke naam par ek parcel mein drugs mile hain. Aap digital arrest mein hain, video call par bane rahein aur kisi ko mat bataiye.", 1, "digital_arrest", "hinglish"),
    ("CBI se bol raha hoon. Aapka Aadhaar money laundering case mein use hua hai. Turant verification fees bhejiye warna gireftar kar liya jayega.", 1, "digital_arrest", "hinglish"),
    ("Aapka SIM illegal activity mein mila hai. Police aapke ghar aa rahi hai, abhi video call join karein aur paise RBI safe account mein transfer karein.", 1, "digital_arrest", "hinglish"),
    ("ನಿಮ್ಮ ಹೆಸರಿನಲ್ಲಿ ಬಂದಿರುವ ಪಾರ್ಸೆಲ್‌ನಲ್ಲಿ ಮಾದಕ ವಸ್ತುಗಳು ಸಿಕ್ಕಿವೆ. ನೀವು ಡಿಜಿಟಲ್ ಅರೆಸ್ಟ್‌ನಲ್ಲಿದ್ದೀರಿ. ವೀಡಿಯೊ ಕರೆಯಲ್ಲಿ ಇರಿ, ಯಾರಿಗೂ ಹೇಳಬೇಡಿ.", 1, "digital_arrest", "kn"),
    ("ಸಿಬಿಐ ಅಧಿಕಾರಿ ಮಾತನಾಡುತ್ತಿದ್ದೇನೆ. ನಿಮ್ಮ ಆಧಾರ್ ಹಣ ವರ್ಗಾವಣೆ ಪ್ರಕರಣದಲ್ಲಿ ಬಳಕೆಯಾಗಿದೆ. ತಕ್ಷಣ ಪರಿಶೀಲನಾ ಶುಲ್ಕ ಕಳುಹಿಸಿ, ಇಲ್ಲದಿದ್ದರೆ ಬಂಧಿಸಲಾಗುತ್ತದೆ.", 1, "digital_arrest", "kn"),
    ("ನಿಮ್ಮ ಸಿಮ್ ಕಾನೂನುಬಾಹಿರ ಚಟುವಟಿಕೆಯಲ್ಲಿ ಬಳಕೆಯಾಗಿದೆ. ಪೊಲೀಸರು ನಿಮ್ಮ ಮನೆಗೆ ಬರುತ್ತಿದ್ದಾರೆ. ಈಗಲೇ ವೀಡಿಯೊ ಕರೆಗೆ ಸೇರಿ.", 1, "digital_arrest", "kn"),
    # ---------- OTP / credential theft ----------
    ("Dear customer, your SBI YONO account will be blocked today. Update your KYC now: http://sbi-kyc-update.xyz/login", 1, "otp_credential", "en"),
    ("We detected a suspicious login on your account. Share the OTP you received to secure it.", 1, "otp_credential", "en"),
    ("Your HDFC NetBanking is suspended. Verify your card number, CVV and OTP at hdfc-secure-verify.top to reactivate.", 1, "otp_credential", "en"),
    ("Bank officer here. I accidentally sent an OTP to your phone, please tell me the code.", 1, "otp_credential", "en"),
    ("Your Aadhaar will be deactivated. Send the OTP received on your mobile to complete verification.", 1, "otp_credential", "en"),
    ("Dear user, your PAN is not linked. Account freeze within 24 hours. Click here to update: bit.ly/pan-upd8", 1, "otp_credential", "en"),
    ("Aapka bank account aaj band ho jayega. KYC update karne ke liye turant is link par click karein aur OTP bhejein.", 1, "otp_credential", "hinglish"),
    ("Aapke card par suspicious transaction hui hai. Apna OTP aur CVV batayein warna card block ho jayega.", 1, "otp_credential", "hinglish"),
    ("ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಖಾತೆಯನ್ನು ಇಂದು ನಿರ್ಬಂಧಿಸಲಾಗುತ್ತದೆ. ಕೆವೈಸಿ ನವೀಕರಿಸಲು ತಕ್ಷಣ ಈ ಲಿಂಕ್ ಕ್ಲಿಕ್ ಮಾಡಿ ಮತ್ತು ಒಟಿಪಿ ಕಳುಹಿಸಿ.", 1, "otp_credential", "kn"),
    ("ನಿಮ್ಮ ಕಾರ್ಡ್‌ನಲ್ಲಿ ಅನುಮಾನಾಸ್ಪದ ವಹಿವಾಟು ನಡೆದಿದೆ. ನಿಮಗೆ ಬಂದ ಒಟಿಪಿ ತಿಳಿಸಿ, ಇಲ್ಲದಿದ್ದರೆ ಕಾರ್ಡ್ ಬ್ಲಾಕ್ ಆಗುತ್ತದೆ.", 1, "otp_credential", "kn"),
    # ---------- fake job ----------
    ("Work from home! Earn Rs 5000 per day liking videos. No experience needed. Pay Rs 999 registration fee to start.", 1, "fake_job", "en"),
    ("Part-time job offer from Amazon. Earn 3000 daily. Join our Telegram group and deposit a refundable security fee.", 1, "fake_job", "en"),
    ("Congratulations, you are selected for a data entry job at Infosys. Pay Rs 1500 for ID card and training kit to confirm.", 1, "fake_job", "en"),
    ("Hiring 100 people for hotel reviews. Task-based income, first pay Rs 500 to unlock the premium task.", 1, "fake_job", "en"),
    ("Ghar baithe kamayein 4000 rupaye roz. Koi experience nahi chahiye. Registration fees 500 rupaye bhejein.", 1, "fake_job", "hinglish"),
    ("Aapka resume select ho gaya hai. Joining letter ke liye 2000 rupaye processing fee turant bhejein.", 1, "fake_job", "hinglish"),
    ("ಮನೆಯಿಂದಲೇ ಕೆಲಸ ಮಾಡಿ, ದಿನಕ್ಕೆ ₹4000 ಗಳಿಸಿ. ಅನುಭವ ಬೇಕಿಲ್ಲ. ನೋಂದಣಿ ಶುಲ್ಕ ₹500 ಪಾವತಿಸಿ.", 1, "fake_job", "kn"),
    ("ನಿಮ್ಮ ಅರ್ಜಿ ಆಯ್ಕೆಯಾಗಿದೆ. ಜಾಯ್ನಿಂಗ್ ಲೆಟರ್‌ಗಾಗಿ ₹2000 ಪ್ರಕ್ರಿಯೆ ಶುಲ್ಕ ತಕ್ಷಣ ಕಳುಹಿಸಿ.", 1, "fake_job", "kn"),
    # ---------- parcel / delivery ----------
    ("Your India Post parcel is held at the depot due to an incomplete address. Pay Rs 25 redelivery fee: http://indiapost-redeliver.top/pay", 1, "parcel_delivery", "en"),
    ("FedEx: your package is stuck at customs. Pay the duty of Rs 1,850 within 12 hours or it will be returned.", 1, "parcel_delivery", "en"),
    ("Delivery attempt failed. Confirm your address and pay the small fee here: bit.ly/parcel-fix", 1, "parcel_delivery", "en"),
    ("Aapka courier address galat hone ki wajah se ruka hua hai. Is link par 30 rupaye bhejein warna return ho jayega.", 1, "parcel_delivery", "hinglish"),
    ("ನಿಮ್ಮ ಪಾರ್ಸೆಲ್ ವಿಳಾಸ ಅಪೂರ್ಣವಾಗಿರುವುದರಿಂದ ಗೋದಾಮಿನಲ್ಲಿ ಉಳಿದಿದೆ. ಈ ಲಿಂಕ್ ಮೂಲಕ ₹30 ಶುಲ್ಕ ಪಾವತಿಸಿ.", 1, "parcel_delivery", "kn"),
    # ---------- investment / lottery ----------
    ("Congratulations! You have won Rs 25,00,000 in the KBC lucky draw. Pay Rs 5,000 tax to claim your prize.", 1, "investment_lottery", "en"),
    ("Join our VIP stock tips group. Guaranteed 30 percent returns every week. Limited seats, deposit now.", 1, "investment_lottery", "en"),
    ("Double your crypto in 7 days. Send USDT to this wallet and receive twice the amount.", 1, "investment_lottery", "en"),
    ("Badhai ho! Aapne 10 lakh ki lottery jeeti hai. Prize paane ke liye pehle 3000 rupaye processing fees bhejein.", 1, "investment_lottery", "hinglish"),
    ("ಅಭಿನಂದನೆಗಳು! ನೀವು ₹10 ಲಕ್ಷ ಲಾಟರಿ ಗೆದ್ದಿದ್ದೀರಿ. ಬಹುಮಾನ ಪಡೆಯಲು ಮೊದಲು ₹3000 ಶುಲ್ಕ ಪಾವತಿಸಿ.", 1, "investment_lottery", "kn"),
    # ---------- UPI / payment ----------
    ("You have received a refund of Rs 4,999. Approve the collect request and enter your UPI PIN to receive the money.", 1, "upi_payment", "en"),
    ("A wrong payment of Rs 8,000 was sent to you. Please return it urgently to this UPI ID, or we will file a police complaint.", 1, "upi_payment", "en"),
    ("Electricity bill unpaid. Power will be cut tonight. Call this number and install AnyDesk to settle the payment.", 1, "upi_payment", "en"),
    ("Aapko 5000 rupaye ka cashback mila hai. Paise lene ke liye apna UPI PIN daalein.", 1, "upi_payment", "hinglish"),
    ("ನಿಮಗೆ ₹5000 ಕ್ಯಾಶ್‌ಬ್ಯಾಕ್ ಬಂದಿದೆ. ಹಣ ಪಡೆಯಲು ನಿಮ್ಮ ಯುಪಿಐ ಪಿನ್ ನಮೂದಿಸಿ.", 1, "upi_payment", "kn"),
    # ---------- legitimate (includes hard cases: real OTP, bank alerts, awareness) ----------
    ("Your OTP for login is 483920. Do not share it with anyone. Valid for 10 minutes.", 0, "legit", "en"),
    ("Rs 2,450.00 debited from A/c XX1234 on 12-Nov at Big Bazaar. Avl bal Rs 15,230. If not you, call the bank on the number printed on your card.", 0, "legit", "en"),
    ("Your electricity bill of Rs 1,120 is due on 5 December. Pay through the official app or at the office counter.", 0, "legit", "en"),
    ("Your Amazon order has been shipped and will arrive on Friday. Track it in the app.", 0, "legit", "en"),
    ("Reminder: your dentist appointment is tomorrow at 10:30 am. Reply C to confirm.", 0, "legit", "en"),
    ("Hi, can you send me the notes from yesterday's lecture?", 0, "legit", "en"),
    ("Dinner at 8 tonight? Mom is making biryani.", 0, "legit", "en"),
    ("Your internship offer letter has been emailed to you. Please read it and reply if you have questions. There are no fees at any stage.", 0, "legit", "en"),
    ("Library notice: the book you reserved is available for pickup till Monday.", 0, "legit", "en"),
    ("Bank alert: for your safety, never share your OTP, PIN or CVV with anyone, including bank staff.", 0, "legit", "en"),
    ("Your cab is arriving in 3 minutes. Driver: Ramesh, KA01AB1234.", 0, "legit", "en"),
    ("College fee receipt for semester 3 has been generated. Download it from the student portal.", 0, "legit", "en"),
    ("Meeting moved to 4 pm tomorrow. Please update your calendar.", 0, "legit", "en"),
    ("Your recharge of Rs 299 is successful. Validity 28 days.", 0, "legit", "en"),
    ("Happy birthday! Have a great year ahead.", 0, "legit", "en"),
    ("Your train PNR 1234567890 is confirmed. Chart will be prepared 4 hours before departure.", 0, "legit", "en"),
    ("Your SIP of Rs 5,000 was processed successfully for November.", 0, "legit", "en"),
    ("Semester exam timetable has been published on the college website.", 0, "legit", "en"),
    ("Doctor's note: take rest for two days and drink plenty of fluids.", 0, "legit", "en"),
    ("Your application was received. We will contact you if shortlisted. We never ask for money during recruitment.", 0, "legit", "en"),
    ("Kal ki class 9 baje hai, project file leke aana.", 0, "legit", "hinglish"),
    ("Aapka OTP 582913 hai. Ise kisi ke saath share na karein.", 0, "legit", "hinglish"),
    ("Bhai, aaj raat khana bahar khayenge? Bata dena.", 0, "legit", "hinglish"),
    ("Aapka bijli ka bill 1200 rupaye baaki hai, 5 tareekh tak official app se bhar dein.", 0, "legit", "hinglish"),
    ("Aapka order kal tak deliver ho jayega. App mein track kar sakte hain.", 0, "legit", "hinglish"),
    ("Mummy ne bola hai shaam ko jaldi ghar aana.", 0, "legit", "hinglish"),
    ("Aapki recharge safal rahi, 28 din ki validity ke saath.", 0, "legit", "hinglish"),
    ("Bank ki taraf se suchna: kisi ke saath apna OTP ya PIN kabhi share na karein.", 0, "legit", "hinglish"),
    ("ನಾಳೆ ತರಗತಿ ಬೆಳಿಗ್ಗೆ 9 ಗಂಟೆಗೆ ಇದೆ, ಪ್ರಾಜೆಕ್ಟ್ ಫೈಲ್ ತನ್ನಿ.", 0, "legit", "kn"),
    ("ನಿಮ್ಮ ಒಟಿಪಿ 482913. ಇದನ್ನು ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ.", 0, "legit", "kn"),
    ("ಇವತ್ತು ರಾತ್ರಿ ಊಟಕ್ಕೆ ಮನೆಗೆ ಬನ್ನಿ, ಅಮ್ಮ ಬಿಸಿಬೇಳೆ ಬಾತ್ ಮಾಡುತ್ತಿದ್ದಾರೆ.", 0, "legit", "kn"),
    ("ನಿಮ್ಮ ವಿದ್ಯುತ್ ಬಿಲ್ ₹1200 ಡಿಸೆಂಬರ್ 5 ರೊಳಗೆ ಅಧಿಕೃತ ಆ್ಯಪ್ ಮೂಲಕ ಪಾವತಿಸಿ.", 0, "legit", "kn"),
    ("ನಿಮ್ಮ ಆರ್ಡರ್ ನಾಳೆ ತಲುಪುತ್ತದೆ. ಆ್ಯಪ್‌ನಲ್ಲಿ ಟ್ರ್ಯಾಕ್ ಮಾಡಬಹುದು.", 0, "legit", "kn"),
    ("ಬ್ಯಾಂಕ್ ಸೂಚನೆ: ನಿಮ್ಮ ಒಟಿಪಿ ಅಥವಾ ಪಿನ್ ಅನ್ನು ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ.", 0, "legit", "kn"),
    ("ನಾಳೆ ಸಂಜೆ 5 ಗಂಟೆಗೆ ಸಭೆ ಇದೆ, ತಪ್ಪದೆ ಬನ್ನಿ.", 0, "legit", "kn"),
    ("ನಿಮ್ಮ ರೀಚಾರ್ಜ್ ₹299 ಯಶಸ್ವಿಯಾಗಿದೆ.", 0, "legit", "kn"),
]

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "category", "language"])
        w.writerows(ROWS)
    n1 = sum(r[1] for r in ROWS)
    print(f"Wrote {len(ROWS)} rows ({n1} scam, {len(ROWS) - n1} legit) to {OUT}")