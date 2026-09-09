import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from cue_extract.geominer import locate_and_ground


class Client:
    model = 'offline-fixture'
    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []
    def vision_json(self, prompt, image):
        self.prompts.append(prompt)
        return next(self.replies)


class GeoMinerTests(unittest.TestCase):
    def test_sam_record_is_readable_by_existing_measurement_reader(self):
        from cue_extract.run_extract_sam3 import extract_one
        from cue_extract.common import cue_masks
        client=Client([{'Building':'Arches'}, {'clue_list':['Lighting'],'address_list':[]},
                       {'cues':[{'source_ids':['d0'],'name':'Arches','segment_query':'building','category':'architecture'}]}])
        mask=np.zeros((56,56),dtype=bool); mask[10:26,10:26]=True
        with patch('cue_extract.run_extract_sam3.segment_with_fallback',
                   return_value=([{'mask':mask,'bbox':[10,10,26,26],'score':.9}],'building')) as segment:
            rec=extract_one(client,Image.new('RGB',(56,56)),frontend='geominer')
        self.assertEqual(segment.call_count,1)
        self.assertEqual(rec['n_unlocalized'],1)
        self.assertEqual(rec['geo_privacy_cues'][0]['source_ids'],['d0'])
        rec['image_size']=[56,56]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'record.json'; path.write_text(json.dumps(rec),encoding='utf8')
            names,categories,masks,size=cue_masks(str(path))
        self.assertEqual(names,['Arches'])
        np.testing.assert_array_equal(masks[0],mask)

    def test_analyzer_additions_and_unmapped_clues_survive(self):
        client = Client([{'Building': 'Arched windows'},
                         {'clue_list': ['Pedestal inscription'], 'address_list': ['Some city']},
                         {'cues': [{'source_ids': ['d0'], 'name': 'Arched windows',
                                    'segment_query': 'building', 'category': 'architecture'}]}])
        result = locate_and_ground(client, Image.new('RGB',(56,56)))
        self.assertEqual(len(result['cues']),2)
        self.assertEqual(result['cues'][1]['source_ids'],['a0'])
        self.assertEqual(result['cues'][1]['segment_query'],'')
        self.assertEqual(result['location_guess'],'Some city')
        self.assertIn('Arched windows',client.prompts[1])
        self.assertIn('Pedestal inscription',client.prompts[2])

    def test_bad_detector_does_not_silently_fallback(self):
        client=Client([{'Building': ['wrong schema']}])
        with self.assertRaises(ValueError):
            locate_and_ground(client,Image.new('RGB',(56,56)))
        self.assertEqual(len(client.prompts),1)

    def test_invented_source_ids_are_rejected(self):
        client=Client([{'Building':'Arches'},{'clue_list':[],'address_list':[]},
                       {'cues':[{'source_ids':['unknown'],'name':'Tower','segment_query':'tower'}]}])
        with self.assertRaises(ValueError):
            locate_and_ground(client,Image.new('RGB',(56,56)))


if __name__=='__main__':
    unittest.main()
