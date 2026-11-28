import importlib.util
import json
import io
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest.mock import patch

import cv2
import h5py
import numpy as np
from PIL import Image

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'maintenance'))
spec=importlib.util.spec_from_file_location('nyu_pipeline',PROJECT/'maintenance/prepare_nyu_h5_test.py')
pipeline=importlib.util.module_from_spec(spec);spec.loader.exec_module(pipeline)


class PipelineTest(unittest.TestCase):
    def test_transport_upgrade_preserves_legacy_receipt_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'recipe.json'
            expected = {'schema': 1, 'stride': 5, 'frame_recipe_version': 1}
            legacy = {'schema': 1, 'stride': 5, 'pipeline_sha256': pipeline.LEGACY_PIPELINE_HASH}
            pipeline.write_json(path, legacy)
            saved = pipeline.resume_recipe(path, expected)
            self.assertEqual(pipeline.signature(saved), pipeline.signature(legacy))
            with self.assertRaises(ValueError):
                pipeline.resume_recipe(path, {**expected, 'stride': 2})

    def raw(self,root):
        source=root/'scratch/raw/bedroom_0003';source.mkdir(parents=True)
        for when in [1.,2.]:
            Image.fromarray(np.zeros((4,4,3),np.uint8)).save(source/f'r-{when:.6f}-1.ppm')
            cv2.imwrite(str(source/f'd-{when:.6f}-1.pgm'),np.ones((4,4),np.uint16))
        pipeline.write_json(source/'.pipeline_owned.json',{'recording':source.name})
        return source

    def test_atomic_output_identity_corruption_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.raw(root);output=root/'h5/bedroom_0003'
            rgb=np.zeros((480,640,3),np.uint8);depth=np.ones((480,640),np.float32);mask=np.ones_like(depth,dtype=bool)
            with patch('depth_project.data.nyu_h5_preprocess.preprocess',return_value=(rgb,depth,mask)):
                result=pipeline.convert_recording(source,output,root/'toolbox.zip',1,'fixed')
            self.assertEqual(result['retained_frames'],2)
            self.assertTrue(pipeline.complete(output,'fixed'))
            with h5py.File(output/'00001.h5') as f:
                self.assertEqual(f.attrs['rgb_timestamp'],1.)
                self.assertEqual(f['rgb'].shape,(3,480,640))
            with self.assertRaises(ValueError):pipeline.complete(output,'different')
            with (output/'00001.h5').open('ab') as f:f.write(b'corruption')
            self.assertFalse(pipeline.complete(output,'fixed'))
            with self.assertRaises(ValueError):
                pipeline.convert_recording(source,output,root/'toolbox.zip',1,'fixed')
            self.assertTrue(source.exists())
            # Owned cleanup never traverses into user's raw directory.
            with self.assertRaises(ValueError):pipeline.cleanup_owned(source,root/'other')
            pipeline.cleanup_owned(source,root/'scratch');self.assertFalse(source.exists())

    def test_interruption_keeps_sources_and_has_no_completion_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.raw(root);stop=threading.Event();stop.set();output=root/'h5'
            with self.assertRaises(InterruptedError):
                pipeline.convert_recording(source,output,root/'toolbox.zip',5,'fixed',stop)
            self.assertTrue(next(source.glob('r-*')).exists())
            self.assertFalse((output/'complete.json').exists())

    def test_truncated_source_is_reported_without_pairing_across_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.raw(root)
            (source / 'r-2.000000-1.ppm').write_bytes(b'P6 4 4 255\n' + bytes(8))
            for frame in (3, 4):
                Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(source / f'r-{frame}.000000-1.ppm')
                cv2.imwrite(str(source / f'd-{frame}.000000-1.pgm'), np.ones((4, 4), np.uint16))
            output = root / 'h5'
            rgb = np.zeros((480, 640, 3), np.uint8)
            depth = np.ones((480, 640), np.float32)
            with patch('depth_project.data.nyu_h5_preprocess.preprocess',
                       return_value=(rgb, depth, depth > 0)):
                result = pipeline.convert_recording(source, output / source.name,
                                                    root / 'toolbox.zip', 1, 'fixed')
            self.assertEqual([row['depth_index'] for row in result['skipped_frames']], [2])
            self.assertEqual([row['depth_index'] for row in result['frames']], [1, 3, 4])
            info = {'rooms': [source.name], 'recordings': {source.name: {'group': source.name}}}
            pipeline.materialize(output, None, info, 'fixed')
            samples = json.loads((output / 'data.json').read_text())['samples']
            self.assertEqual([(row['previous_id'], row['current_id']) for row in samples],
                             [('00003', '00004')])

    def test_plan_covers_all_test_scenes_and_excludes_train_aliases(self):
        split=json.loads((PROJECT/'storage/part3_b/video_split_v2.json').read_text())
        catalog=json.loads((PROJECT/'storage/part3_b/nyu_raw_catalog_v2.json').read_text())
        archives=json.loads((PROJECT/'storage/nyuv2_full_download_manifest.json').read_text())['archives']
        info=pipeline.plan(split,catalog,archives,5)
        self.assertEqual(len(info['rooms']),215)
        self.assertEqual(len(info['recordings']),240)
        self.assertEqual(info['expected_h5_frames'],42270)
        self.assertFalse(set(info['recordings']) & set(split['nyu_excluded_video_test_recordings']))

    def test_end_to_end_cleanup_and_failure_retention(self):
        for mode,failing in [('ranges',False),('archive',False),('ranges',True),('ranges','unowned')]:
            with self.subTest(mode=mode,failing=failing),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);source=self.raw(root);buffer=io.BytesIO()
                with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
                    for p in source.iterdir():
                        if p.suffix in ('.ppm','.pgm'):z.write(p,source.name+'/'+p.name)
                payload=buffer.getvalue();toolbox=root/'toolbox/toolbox_nyu_depth_v2.zip';toolbox.parent.mkdir();toolbox.write_bytes(b'fixture')
                keep=root/'raw/user_owned.txt';keep.parent.mkdir();keep.write_text('keep')
                if failing=='unowned':
                    stage=root/'.nyu_h5_pipeline_v3/raw'/source.name;stage.mkdir(parents=True);(stage/'user_file.txt').write_text('keep')
                entry={'name':'fixture.zip','url':'https://unused','bytes':len(payload),'md5':'unused'}
                info={'rooms':[source.name],'recordings':{source.name:{'group':source.name,'archive':entry['name'],'rgb_images':2,'depth_images':2}},'archives':[entry],'excluded_recordings':[]}
                def local_archive(entry,path,stop):path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload);return path
                argv=['prepare_nyu_h5_test','--root',str(root),'--stride','1','--mode',mode,'--no-materialize']
                rgb=np.zeros((480,640,3),np.uint8);depth=np.ones((480,640),np.float32);mask=np.ones_like(depth,dtype=bool)
                with ExitStack() as stack:
                    stack.enter_context(patch.object(sys,'argv',argv));stack.enter_context(patch.object(pipeline,'plan',return_value=info))
                    class LocalRange(io.BytesIO):
                        def prefetch_through(self, offset):
                            pass

                    stack.enter_context(patch.object(pipeline,'RangeReader',side_effect=lambda *a, **kw:LocalRange(payload)))
                    stack.enter_context(patch.object(pipeline,'download_archive',side_effect=local_archive))
                    stack.enter_context(patch('depth_project.data.nyu_h5_preprocess.load_cbf'))
                    stack.enter_context(patch('depth_project.data.nyu_h5_preprocess.preprocess',side_effect=RuntimeError('conversion failed') if failing else None,return_value=(rgb,depth,mask)))
                    if failing:
                        with self.assertRaises(ValueError if failing=='unowned' else RuntimeError):pipeline.main()
                    else:pipeline.main()
                stage=root/'.nyu_h5_pipeline_v3/raw'/source.name
                self.assertTrue(keep.exists())
                self.assertEqual(stage.exists(),bool(failing))
                output=root/'h5/test_video'
                if not failing:
                    self.assertEqual(json.loads((output/'index.json').read_text())['pairs'],1)
                    self.assertFalse((root/'.nyu_h5_pipeline_v3/archives/fixture.zip').exists())
                else:self.assertFalse((output/source.name/'complete.json').exists())


if __name__=='__main__':unittest.main()
