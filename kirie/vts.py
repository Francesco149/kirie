"""kirie vts NAME...: models ready for VTube Studio, in one zip: for each a folder to copy, with the tracking already mapped to its parameters, a hotkey
for every expression and an icon, and a page that says where it goes and what to look at. -> runs/_vts/kirie-vts.zip

VTube Studio keeps its set-up for a model in NAME.vtube.json beside the model and writes that file itself ("Auto-Setup"). Ours has the same form (compared
with files saved by VTube Studio 1.23 to 1.28). If it should ever be refused: delete it, and Auto-Setup does the rest, because the parameters have the standard names."""
import base64, html, io, json, shutil, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image
from . import arms
from .cast import ROOT, Cast
from .look import Shot

SAVED = "1.28.15"                                                                          # the version whose form this is
# name, input, from, to, gives from, to, parameter, smoothing. The input's range is narrower than the parameter's where a camera hardly ever reports the end of it: an open eye reads .5 to .8
MAP = [("Face Left/Right Rotation", "FaceAngleX", -30, 30, -30, 30, "ParamAngleX", 15), ("Face Up/Down Rotation", "FaceAngleY", -20, 20, -30, 30, "ParamAngleY", 15), ("Face Lean Rotation", "FaceAngleZ", -30, 30, -30, 30, "ParamAngleZ", 30),
       ("Body Rotation X", "FaceAngleX", -30, 30, -10, 10, "ParamBodyAngleX", 20), ("Body Rotation Y", "FaceAngleY", -30, 30, -10, 10, "ParamBodyAngleY", 20), ("Body Rotation Z", "FaceAngleZ", -30, 30, -10, 10, "ParamBodyAngleZ", 20),
       ("Eye Open Left", "EyeOpenLeft", 0, 1, 0, 1.9, "ParamEyeLOpen", 10), ("Eye Open Right", "EyeOpenRight", 0, 1, 0, 1.9, "ParamEyeROpen", 10), ("Eye Smile Left", "MouthSmile", .6, 1, 0, 1, "ParamEyeLSmile", 10), ("Eye Smile Right", "MouthSmile", .6, 1, 0, 1, "ParamEyeRSmile", 10),
       ("Eye X", "EyeRightX", -1, 1, 1, -1, "ParamEyeBallX", 8), ("Eye Y", "EyeRightY", -1, 1, -1, 1, "ParamEyeBallY", 8),
       ("Brow Height Left", "Brows", 0, 1, -1, 1, "ParamBrowLY", 10), ("Brow Height Right", "Brows", 0, 1, -1, 1, "ParamBrowRY", 10), ("Brow Form Left", "Brows", 0, 1, -1, 1, "ParamBrowLForm", 15), ("Brow Form Right", "Brows", 0, 1, -1, 1, "ParamBrowRForm", 15),
       ("Mouth Smile", "MouthSmile", 0, 1, -1, 1, "ParamMouthForm", 0), ("Mouth Open", "MouthOpen", 0, 1, 0, 2.1, "ParamMouthOpenY", 0), ("Auto Breath", "", 0, 1, 0, 1, "ParamBreath", 0),
       ("Hand Right X", "HandRightPositionX", -10, 10, 1, -1, "ParamArmRX", 25), ("Hand Right Y", "HandRightPositionY", -10, 10, -1, 1, "ParamArmRY", 25), ("Hand Left X", "HandLeftPositionX", -10, 10, -1, 1, "ParamArmLX", 25), ("Hand Left Y", "HandLeftPositionY", -10, 10, -1, 1, "ParamArmLY", 25)]      # (outwards is + for either hand; without hand tracking the inputs stay at 0. They do something only while a pose is up)
KEYS = [*(f"N{i}" for i in range(1, 10)), "N0", *"QWERTYUIOP"]                              # with Alt: first the faces, then her poses and hands
SAY = dict(happy="eyes shut, laughing", smile="soft smile", angry="angry", sad="sad", smug="smug", blush="red cheeks", wink="wink", rest="her own resting face (leave it on)")
ZERO, ONE = dict(r=0.0, g=0.0, b=0.0, a=1.0), dict(r=1.0, g=1.0, b=1.0, a=1.0)


def hotkey(model, name, key):
    return dict(HotkeyID=uuid.uuid5(uuid.NAMESPACE_URL, f"kirie/{model}/{name}").hex, Name=name, Action="ToggleExpression", File=f"{name}.exp3.json", Folder="", Position=dict(X=0.0, Y=0.0, Z=0.0, Rotation=0.0),
                ColorOverlay=dict(On=False, IsStaticColor=False, Display=-1, WindowName="", IncludeLeft=False, IncludeMid=False, IncludeRight=False, BaseValue=0, OverlayValue=0, Smoothing=0, IncludeItems=False, StaticColor=ZERO), ColorScreenMultiplyPreset=dict(ArtMeshMultiplyAndScreenColors=[]),
                HandGestureSettings=dict(GestureLeft="", GestureRight="", GestureCombinator="AND", AllowMirroredGesture=False, DeactivateExpWhenGestureNotDetected=False, SecondsUntilDetection=.5, SecondsDetected=0.0, PercentDetected=0.0), LoadModelSettings=dict(LoadAtCurrentPosition=True),
                Triggers=dict(Trigger1="Alt", Trigger2=key, Trigger3="", ScreenButton=-1), IsGlobal=True, IsActive=True, Minimized=False, StopsOnLastFrame=False, DeactivateAfterKeyUp=False, OnlyLoadOneRandomItem=False, DeactivateAfterSeconds=False, DeactivateAfterSecondsAmount=10.0, FadeSecondsAmount=.25, OnScreenHotkeyColor=ONE)


def config(name, stem, params, expressions):
    """what VTube Studio would write after Auto-Setup, with the hotkeys set"""
    now = datetime.now(timezone.utc); P = [dict(Folder="", Name=n, Input=i, InputRangeLower=float(a), InputRangeUpper=float(b), OutputRangeLower=float(c), OutputRangeUpper=float(d), ClampInput=i == "MouthSmile" and a > 0, ClampOutput=False, UseBlinking=False, UseBreathing=not i, OutputLive2D=p, Smoothing=s, Minimized=False) for n, i, a, b, c, d, p, s in MAP if p in params]
    return dict(Version=1, Name=name, ModelID=uuid.uuid5(uuid.NAMESPACE_URL, f"kirie/{stem}").hex, FileReferences=dict(Icon=f"ico_{stem}.png", Model=f"{stem}.model3.json", IdleAnimation="", IdleAnimationWhenTrackingLost=""),
                ModelSaveMetadata=dict(LastSavedVTubeStudioVersion=SAVED, LastSavedPlatform="Steam", LastSavedDateUTC=f"{now:%A, %d %B %Y, %H:%M:%S}", LastSavedDateLocalTime=f"{now:%A, %d %B %Y, %H:%M:%S}", LastSavedDateUnixMillisecondTimestamp=str(int(now.timestamp() * 1000))),
                SavedModelPosition=dict(Position=dict(x=0.0, y=0.0, z=0.0), Rotation=dict(x=0.0, y=0.0, z=0.0, w=1.0), Scale=dict(x=1.0, y=1.0, z=1.0)), ModelPositionMovement=dict(Use=False, X=6, Y=8, Z=11, SmoothingX=10, SmoothingY=10, SmoothingZ=10),
                ItemSettings=dict(OnlyMoveWhenPinned=False, AllowNormalHotkeyTriggers=True, Multiplier_HeadAngleX=1.0, Multiplier_HeadAngleY=1.0, Multiplier_HeadAngleZ=1.0, Shift_HeadAngleX=0.0, Shift_HeadAngleY=0.0, Smoothing_HeadAngleX=15.0, Smoothing_HeadAngleY=15.0, Smoothing_HeadAngleZ=15.0),
                PhysicsSettings=dict(Use=True, UseLegacyPhysics=False, Live2DPhysicsFPS=3, PhysicsStrength=50, WindStrength=0, DraggingPhysicsStrength=0), GeneralSettings=dict(TimeUntilTrackingLostIdleAnimation=0.0, WorkshopSharingForbidden=True, EnableExpressionSaving=False), ParameterSettings=P,
                Hotkeys=[hotkey(stem, e, k) for k, e in zip(KEYS, expressions)], HotkeySettings=dict(UseOnScreenHotkeys=False, UseKeyboardHotkeys=True, SendOnScreenHotkeysToPC=True, OnScreenHotkeyAlpha=75),
                ArtMeshDetails=dict(ArtMeshesExcludedFromPinning=[], ArtMeshesThatDeleteItemsOnDrop=[], ArtMeshSceneLightingMultipliers=[], ArtMeshMultiplyAndScreenColors=[]), ParameterCustomization=dict(ParametersExcludedFromVNetSmoothing=[]),
                PhysicsCustomizationSettings=dict(PhysicsMultipliersPerPhysicsGroup=[], WindMultipliersPerPhysicsGroup=[], DraggingPhysicsMultipliersPerPhysicsGroup=[]), FolderInfo=dict(HotkeyFolders=[], ConfigItemFolders=[]), SavedActiveExpressions=[])


def folder(c, out):
    """one model, as VTube Studio wants it -> what the page says about it"""
    ex = c.run / "model/export"; m3 = next(ex.glob("*.model3.json")); stem = m3.name[:-len(".model3.json")]; j = json.loads(m3.read_text()); d = out / f"kirie_{stem}"; R = j["FileReferences"]; E = [e["Name"] for e in R.get("Expressions", [])]
    for f in [m3.name, R["Moc"], R["Physics"], R["DisplayInfo"], *R["Textures"], *[e["File"] for e in R.get("Expressions", [])]]: (d / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(ex / f, d / f)      # only what the model names; a file that is missing stops it here and not on the other machine
    rest = {p: c.t["rest"][p] - v for p, v in json.loads((c.run / "model/parts.json").read_text()).get("drawn", {}).items()}
    if rest: E.append("rest"); (d / "expressions/rest.exp3.json").write_text(json.dumps(dict(Type="Live2D Expression", FadeInTime=.25, FadeOutTime=.25, Parameters=[dict(Id=p, Value=round(v, 3), Blend="Add") for p, v in rest.items()])))      # the tracking writes over the model's defaults: here her resting face has to be an expression
    E.sort(key=lambda e: e.startswith(("pose_", "hand_")))                                  # the faces keep their keys
    S = Shot(m3, [{}]); params = {p["id"] for p in S.j["params"]}; h = json.loads((c.run / "face.json").read_text())["head"]; r = h["R"]; y = (h["crown"] + h["chin"]) / 2 - .12 * r; w = 1.75 * r; im = Image.fromarray(S.draw(0, (h["cx"] - w, y - w, h["cx"] + w, y + w), 512, bg=(222, 213, 200), smooth=2)); im.save(d / f"ico_{stem}.png")
    (d / f"{stem}.vtube.json").write_text(json.dumps(config(c.t.get("name", c.name), stem, params, E), indent=1)); return dict(name=c.t.get("name", c.name), dir=d.name, icon=im, expressions=E, say=arms.words(c), whole=bool(c.sheets()), mb=sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6)


def page(models):
    u = lambda im: (lambda o: (im.resize((220, 220), Image.LANCZOS).save(o, "JPEG", quality=86), "data:image/jpeg;base64," + base64.b64encode(o.getvalue()).decode())[1])(io.BytesIO()); M = {k: v for m in models for k, v in m["say"].items()}; E = max((m["expressions"] for m in models), key=len)
    return (ROOT / "web/vts.html").read_text().replace("<!--MODELS-->", "".join(f'<figure><img alt="" src="{u(m["icon"])}"><figcaption><b>{html.escape(m["name"])}</b>{"head to shoes" if m["whole"] else "upper body"}<code>{m["dir"]}</code></figcaption></figure>' for m in models)).replace("<!--KEYS-->", "".join(f"<tr><td><kbd>Alt</kbd> + <kbd>{k.removeprefix("N")}</kbd></td><td>{html.escape(SAY.get(e) or M.get(e, e))}</td></tr>" for k, e in zip(KEYS, E)))


def pack(names, out=None):
    out = Path(out) if out else ROOT / "runs/_vts"; d = out / "kirie-vts"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); M = []
    for n in names: M.append(folder(Cast(n), d / "Live2DModels")); print(f"  {M[-1]['name']}: {M[-1]['mb']:.0f} MB", flush=True)
    (d / "START HERE.html").write_text(page(M), encoding="utf-8"); z = out / "kirie-vts.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as f:                                  # (pictures do not get smaller)
        for p in sorted(d.rglob("*")):
            if p.is_file(): f.write(p, p.relative_to(out).as_posix(), zipfile.ZIP_STORED if p.suffix == ".png" else zipfile.ZIP_DEFLATED)
    print(f"  {z}  {z.stat().st_size / 1e6:.0f} MB"); return z
