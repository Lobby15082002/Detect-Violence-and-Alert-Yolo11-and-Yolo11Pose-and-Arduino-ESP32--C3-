import paho.mqtt.client as mqtt
import time

# Cấu hình
MQTT_BROKER = "broker.hivemq.com"
MQTT_TOPIC = "canhbao/baodong"

client = mqtt.Client()

def send_alert_once():
    try:
        client.connect(MQTT_BROKER, 1883, 60)
        
        print("Đang gửi tín hiệu BẬT qua Internet...")
        client.publish(MQTT_TOPIC, "ON")
        
        time.sleep(2)
        
        client.disconnect()
        print("Đã gửi thành công và ngắt kết nối.")
    except Exception as e:
        print(f"Lỗi: {e}")

if __name__ == "__main__":
    send_alert_once()