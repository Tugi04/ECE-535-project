import serial
import socket

COM_PORT = "COM3"          # Match your nRF52 DK COM port
BAUD_RATE = 460800
UDP_IP = "127.0.0.1"
UDP_PORT = 5000

MAGIC = b"\xAA\x55\xA5\x5A"
PAYLOAD_SIZE = 1 + 8 + (64 * 4)  # 265 bytes

ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print(f"Bridging {COM_PORT} ({BAUD_RATE} baud) -> UDP {UDP_IP}:{UDP_PORT}...")

buf = bytearray()
pkt_count = 0

try:
    while True:
        chunk = ser.read(512)
        if not chunk:
            continue
        buf.extend(chunk)

        while True:
            idx = buf.find(MAGIC)
            if idx == -1:
                # Keep last 3 bytes in case MAGIC spans reads
                if len(buf) > 3:
                    del buf[:-3]
                break

            # Discard garbage before sync header
            if idx > 0:
                del buf[:idx]

            if len(buf) < 4 + PAYLOAD_SIZE:
                break

            payload = bytes(buf[4 : 4 + PAYLOAD_SIZE])
            del buf[: 4 + PAYLOAD_SIZE]

            sock.sendto(payload, (UDP_IP, UDP_PORT))
            pkt_count += 1
            if pkt_count % 31 == 0:  # Print status ~once per second
                print(f"Forwarded {pkt_count} UDP packets")
except KeyboardInterrupt:
    print("\nStopped bridge.")
finally:
    ser.close()
    sock.close()