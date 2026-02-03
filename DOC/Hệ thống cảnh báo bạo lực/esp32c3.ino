#include <WiFi.h>
#include <PubSubClient.h>

const char *ssid = "Hoang Huy";
const char *password = "15082002";

// Cấu hình MQTT
const char *mqtt_server = "broker.hivemq.com";
const char *mqtt_topic = "canhbao/baodong";

// Chân kết nối
const int ledPin = 1;
const int buttonPin = 2;

// Debounce cho nút nhấn
unsigned long lastDebounceTime = 0;
const unsigned long debounceDelay = 200;

// Trạng thái đèn
bool ledState = false;

// Client WiFi và MQTT
WiFiClient espClient;
PubSubClient client(espClient);

void callback(char *topic, byte *payload, unsigned int length)
{
    String message = "";
    for (int i = 0; i < length; i++)
    {
        message += (char)payload[i];
    }

    Serial.print("Nhận message từ topic ");
    Serial.print(topic);
    Serial.print(": ");
    Serial.println(message);

    if (message == "ON")
    {
        ledState = true;
        digitalWrite(ledPin, HIGH);
        Serial.println("Đèn đã được bật (chân GPIO1)");
    }
}

void reconnect()
{
    while (!client.connected())
    {
        Serial.print("Đang kết nối MQTT...");
        String clientId = "ESP32Client-";
        clientId += String(random(0xffff), HEX);

        if (client.connect(clientId.c_str()))
        {
            Serial.println("Đã kết nối MQTT");
            client.subscribe(mqtt_topic);
            Serial.println("Đã subscribe topic: canhbao/baodong");
        }
        else
        {
            Serial.print("Lỗi kết nối MQTT, rc=");
            Serial.print(client.state());
            Serial.println(" - Thử lại sau 5 giây");
            delay(5000);
        }
    }
}

void setup()
{
    Serial.begin(9600);

    // Cấu hình chân
    pinMode(ledPin, OUTPUT);
    digitalWrite(ledPin, LOW);

    pinMode(buttonPin, INPUT_PULLUP);

    // Kết nối WiFi
    Serial.println();
    Serial.print("Đang kết nối WiFi ");
    Serial.print(ssid);

    WiFi.begin(ssid, password);
    while (WiFi.status() != WL_CONNECTED)
    {
        delay(500);
        Serial.print(".");
    }

    Serial.println();
    Serial.println("Đã kết nối WiFi");
    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());

    // Cấu hình MQTT
    client.setServer(mqtt_server, 1883);
    client.setCallback(callback);

    Serial.println("Hệ thống sẵn sàng. Chờ tín hiệu báo động...");
}

void loop()
{
    if (!client.connected())
    {
        reconnect();
    }
    client.loop();

    if (ledState)
    {
        int buttonState = digitalRead(buttonPin);

        if (buttonState == LOW && (millis() - lastDebounceTime) > debounceDelay)
        {
            ledState = false;
            digitalWrite(ledPin, LOW);
            Serial.println("Nút đã được nhấn - Đèn tắt (chân GPIO1)");
            lastDebounceTime = millis();
        }
    }
}