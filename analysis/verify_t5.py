import io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    from export_to_esp32 import load_data
df=load_data()
for f in ["latency_ms","packet_loss_pct","packet_rate_hz","packet_size_bytes","mode_switches_last_5s","vehicle_speed_mps"]:
    print(f, {L:(round(g[f].median(),1),round(g[f].quantile(.9),1)) for L,g in df.groupby('label')})
print('r(lat,loss)=%.2f'%df.latency_ms.corr(df.packet_loss_pct))
print(df.groupby('label').size().to_dict(), df.run_id.nunique())
