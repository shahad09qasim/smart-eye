import streamlit as st
from openai import OpenAI

# 🔑 حط مفتاحك هنا
client = OpenAI(api_key="YOUR_API_KEY_HERE")

st.set_page_config(page_title="🇮🇶 مساعد عراقي", page_icon="🇮🇶")

st.title("🇮🇶 مساعد عراقي")

# حفظ المحادثة
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": "احچي باللهجة العراقية، خفيف دم، ودي، وساعد المستخدم بشكل بسيط."
        }
    ]

# عرض الرسائل القديمة
for msg in st.session_state.messages[1:]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# إدخال المستخدم
user_input = st.chat_input("اكتب هنا...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=st.session_state.messages
        )

        reply = response.choices[0].message.content

    except Exception as e:
        reply = f"صار خطأ 😅: {e}"

    st.session_state.messages.append({"role": "assistant", "content": reply})

    with st.chat_message("assistant"):
        st.write(reply)