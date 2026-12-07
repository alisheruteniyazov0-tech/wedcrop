import telebot
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import io
from PIL import Image

# Telegram bot tokeni
BOT_TOKEN = '9014715386:AAHtMy87hrw6Pr2ADxOt4_xC_DN2pkzhK74'
bot = telebot.TeleBot(BOT_TOKEN)

# Modelni yuklash
print("Model yuklanmoqda...")
loaded_model = load_model('weedcrop_cnn_model.keras')
class_names = ['crop', 'weed']  # Model o'qitilgan tartibda
print("Model yuklandi. Bot ishga tushishga tayyor!")

@bot.message_handler(commands=['start', 'help'])
def send_welcome(message):
    bot.reply_to(message, "Assalomu alaykum! Menga ekin yoki begona o't rasmini yuboring, men uni tasniflab beraman.")

@bot.message_handler(content_types=['photo'])
def handle_photo(message):
    try:
        bot.reply_to(message, "Rasm qabul qilindi. Tahlil qilinmoqda...")

        # Rasmni yuklab olish
        file_info = bot.get_file(message.photo[-1].file_id)
        downloaded_file = bot.download_file(file_info.file_path)

        # Rasmni PIL orqali o'qish va qayta o'lchamlash
        img = Image.open(io.BytesIO(downloaded_file))
        img = img.resize((128, 128))

        # Model uchun tayyorlash
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

        # Bashorat qilish
        predictions = loaded_model.predict(img_array)

        # Eng yuqori ehtimollikni aniqlash
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = class_names[predicted_class_idx]
        confidence = predictions[0][predicted_class_idx] * 100

        # Natijani o'zbek tilida yuborish
        uz_class = "Ekin (Crop)" if predicted_class == 'crop' else "Begona o't (Weed)"

        response_text = f"📊 **Tahlil natijasi:**\n\n"
        response_text += f"Sinf: *{uz_class}*\n"
        response_text += f"Ishonch: *{confidence:.2f}%*"

        bot.reply_to(message, response_text, parse_mode='Markdown')

    except Exception as e:
        bot.reply_to(message, f"Xatolik yuz berdi: {str(e)}")

print("Bot ishlamoqda...")
bot.infinity_polling()