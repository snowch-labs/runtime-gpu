// SPDX-License-Identifier: MIT
import test from 'node:test';
import assert from 'node:assert/strict';
import {createPeerTransport,transportProfiles,bindPeerReport} from '../runtime/js/peer-transport.mjs';
test('directed links and sequential model time',()=>{
 const model=createPeerTransport({links:{'0:1':{latencyUs:2,bandwidthGBps:10}}});
 assert.equal(model.canAccess(1,0),true);assert.equal(model.canAccess(0,1),false);
 assert.equal(model.canAccess(2,0),false);
 assert.throws(()=>model.record(1,0,4),/Invalid peer copy/);
 assert.throws(()=>model.record(0,1,0),/Invalid peer copy/);
 model.record(0,1,4);model.record(0,1,4);
 assert.deepEqual(model.report(),{links:[{from:0,to:1,transfers:2,bytes:8,latencyUs:2,bandwidthGBps:10,modeledUs:4.0008}],totalUs:4.0008});
 assert.throws(()=>createPeerTransport({links:{'0:2':{latencyUs:1,bandwidthGBps:1}}}),/Invalid directed/);
});
test('profiles and run-bound evidence',()=>{
 const p=createPeerTransport(transportProfiles.nvlink);
 assert.equal(p.report().totalUs,0);
 p.record(1,0,2);
 const transportReport={profile:'nvlink',...p.report()},reply={runId:'a',transportReport};
 assert.equal(bindPeerReport(reply,'a','nvlink').totalUs,1.00004);
 assert.equal(bindPeerReport(reply,'b','nvlink'),null);
 assert.equal(bindPeerReport(reply,'a','pcie'),null);
 assert.equal(bindPeerReport({...reply,error:'failure'},'a','nvlink'),null);
 assert.equal(bindPeerReport({...reply,transportReport:{...transportReport,totalUs:0}},'a','nvlink'),null);
 assert.equal(createPeerTransport(transportProfiles.disconnected).canAccess(1,0),false);
});
