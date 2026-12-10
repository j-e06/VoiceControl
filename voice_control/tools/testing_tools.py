# test tools
def blink_led(pin: int):
    # Lazy import so missing GPIO hardware doesn't prevent voice navigation.
    from gpiozero import LED
    from time import sleep

    led = LED(pin)
    try:
        led.on()
        sleep(1)
        led.off()
        return {'blink': True, 'pin': pin, 'blink_time': 1}
    finally:
        led.close()


def hello_user():
    # Speaking is done by the dialogue/TTS layer (one shared Piper voice,
    # varied replies).  This tool only reports that a greeting was requested.
    return {'greeting': True}
