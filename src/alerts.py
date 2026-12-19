"""Alert store for the Alert Center (session-scoped, no database).

An alert is created from a REAL model output: a Critical/High flow found while scoring a file or during
the live replay. Alerts can be acknowledged (never edited or deleted: detection records stay auditable).
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

ACTIONS = {
    "ddos": "Rate-limit the source and enable SYN/UDP flood protection on the target service.",
    "dos": "Rate-limit or temporarily block the source; check the service for resource exhaustion.",
    "scanning": "Block the scanning host at the IoT gateway; review which ports answered.",
    "backdoor": "Isolate the destination host and inspect it for a remote-access implant.",
    "ransomware": "Isolate the host immediately; block SMB (445), RPC (135) and port 4444 between IoT segments.",
    "injection": "Inspect the HTTP request; put the web service behind a WAF and validate inputs.",
    "xss": "Inspect the HTTP content; enable output encoding / WAF rules on the web service.",
    "password": "Lock the targeted account after repeated failures; disable plain FTP; enforce MFA.",
    "mitm": "Enable dynamic ARP inspection / DNSSEC; verify gateway and DNS responses.",
    "normal": "Probably benign: flagged only by the anomaly detector — review if it repeats.",
}
COLUMNS = ["id", "time", "source", "risk", "pred_type", "p_attack", "anomaly_score", "row", "src_ip", "dst_ip",
           "proto", "service", "conn_state", "dst_port", "true_type", "action", "acknowledged", "ack_time"]


class AlertStore:
    def __init__(self):
        self.items: list[dict] = []
        self._keys: set = set()

    def add(self, *, source: str, row, risk: str, pred_type: str, p_attack: float, anomaly_score: float,
            flow: dict | None = None, true_type: str | None = None) -> bool:
        key = (source, row)
        if key in self._keys:
            return False
        flow = flow or {}
        self._keys.add(key)
        self.items.append({
            "id": len(self.items) + 1, "time": dt.datetime.now().strftime("%H:%M:%S"), "source": source, "risk": risk,
            "pred_type": pred_type, "p_attack": round(float(p_attack), 4),
            "anomaly_score": round(float(anomaly_score), 4) if anomaly_score == anomaly_score else None, "row": row,
            "src_ip": flow.get("src_ip", ""), "dst_ip": flow.get("dst_ip", ""), "proto": flow.get("proto", ""),
            "service": flow.get("service", ""), "conn_state": flow.get("conn_state", ""),
            "dst_port": flow.get("dst_port", ""), "true_type": true_type or "", "action": ACTIONS.get(pred_type, ""),
            "acknowledged": False, "ack_time": ""})
        return True

    def add_frame(self, df: pd.DataFrame, source: str, row_col: str = "row_number") -> int:
        n = 0
        for _, r in df.iterrows():
            n += self.add(source=source, row=int(r[row_col]), risk=r["risk_level"], pred_type=str(r["pred_type"]),
                          p_attack=r["p_attack"], anomaly_score=r.get("anomaly_score", float("nan")), flow=r.to_dict(),
                          true_type=r["type"] if "type" in r.index else None)
        return n

    def acknowledge(self, ids) -> int:
        n = 0
        now = dt.datetime.now().strftime("%H:%M:%S")
        for a in self.items:
            if a["id"] in set(ids) and not a["acknowledged"]:
                a["acknowledged"], a["ack_time"] = True, now
                n += 1
        return n

    def unacknowledged(self) -> int:
        return sum(not a["acknowledged"] for a in self.items)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.items, columns=COLUMNS)
