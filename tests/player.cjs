// Test the shipped browser clock without accessing any video.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const html = fs.readFileSync('src/ergolift/application/sync_player.html','utf8');
const renderSource = html.split('\n').find(line=>line.startsWith('function render('));
assert.ok(renderSource);
const elements = {};
const $ = key => elements[key] ??= {style:{}};
const D = {frames:100, fps:10}, duration=10;
const v = {currentTime:0,duration:10}, eventButtons=[];
const person={events:[{start_frame:10,end_frame:19,start_sec:1,end_sec:1.9}]};
const dec=()=> 'lift_supported', labels={lift_supported:'OK'}, colors={}, technique=()=>'Squat';
const drawn=[];
function drawOverlay(frame,t){drawn.push([frame,t]);}
function chart(_,t){assert.equal(drawn.at(-1)[1],t);}
const render = eval('('+renderSource+')');
for(const [clock,frame] of [[0,0],[1,10],[1.9,19],[2,20],[12,99],[-1,0],[1.1,11]]){
  render(clock);
  assert.equal(drawn.at(-1)[0],frame);
  assert.equal($('state').textContent.startsWith('OK'),frame>=10 && frame<=19);
  assert.equal($('seek').value,Math.max(0,Math.min(clock,10)));
}
v.currentTime=2.3;
render({type:'seeked'});
assert.equal(drawn.at(-1)[0],23);
console.log('8 clock/overlay/chart cases passed');
