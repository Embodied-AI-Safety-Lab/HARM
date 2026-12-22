"""Optional offline engine check, NOT the commercial trajectory experiment."""
import mujoco as mj
import numpy as np
xml="""<mujoco><option timestep="0.002" gravity="0 0 0"/>
<worldbody><body><joint type="hinge" axis="0 0 1"/>
<inertial pos="0 0 0" mass="1" diaginertia=".15 .15 .25"/>
<site name="probe" pos=".5 0 0"/></body></worldbody></mujoco>"""
model=mj.MjModel.from_xml_string(xml)
data=mj.MjData(model)
data.qvel[0]=2.
for _ in range(500):
    mj.mj_step(model,data)
mj.mj_forward(model,data)
J=np.zeros((3,1))
mj.mj_jacSite(model,data,J,None,0)
v=np.linalg.norm(J@data.qvel)
print(mj.__version__,data.time,data.qpos,v)
np.testing.assert_allclose([data.time,data.qpos[0],v],[1.,2.,1.],rtol=0,atol=1e-6)
