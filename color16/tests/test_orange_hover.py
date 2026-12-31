from color16.cup_brake import brake_enabled


def test_new_setting_changes_only_orange_hover():
    for color in ("orange","white","black","gray"):
        for slot in range(4):
            key = f"slot/{color}/{slot}"
            for phase in range(8):
                for hover in (False, True):
                    old = key == "slot/white/0" and (phase == 1 or (phase == 0 and hover))
                    assert brake_enabled(phase, key, hover, False) == old
                    assert brake_enabled(phase, key, hover, True) == (old or (color == "orange" and phase == 0))
