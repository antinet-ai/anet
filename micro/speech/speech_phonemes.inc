#include <string.h> // strlen()
//#include <stdlib.h>
#include <stddef.h> // define NULL
#include "speech_phoneme_tables.h"
#include "speech_state.h"

//standard sam sound
static unsigned char speed = 72;
static unsigned char pitch = 64;
static unsigned char mouth = 128;
static unsigned char throat = 128;
static int singmode = 0;

static unsigned char mem39;
static unsigned char mem44;
static unsigned char mem47;
static unsigned char mem49;
static unsigned char mem50;
static unsigned char mem51;
static unsigned char mem53;
static unsigned char mem56;

static unsigned char mem59=0;

static unsigned char phoneme_a, phoneme_x, phoneme_y;

#define input (samdata->sam.input)
#define stress (samdata->sam.stress)
#define phonemeLength (samdata->sam.phonemeLength)
#define phonemeindex (samdata->sam.phonemeindex)
#define phonemeIndexOutput (samdata->sam.phonemeIndexOutput)
#define stressOutput (samdata->sam.stressOutput)
#define phonemeLengthOutput (samdata->sam.phonemeLengthOutput)



// contains the final soundbuffer
static int bufferpos=0;
//char *buffer = NULL;


static void SetInput(char *_input)
{
	int i, l;
	l = (int)strnlen(_input, 254);
	if (l > 254) l = 254;
	for(i=0; i<l; i++)
		input[i] = _input[i];
	input[l] = 0;
}

//char* GetBuffer(){return buffer;};

static void Init();
static int Parser1();
static void Parser2();
static int SpeechMain(void (*cb)(void *, unsigned char), void *cbd);
static void CopyStress();
static void SetPhonemeLength();
static void AdjustLengths();
static void Code41240();
static void Insert(unsigned char position, unsigned char mem60, unsigned char inserted_stress, unsigned char mem58);
static void InsertBreath();
static void PrepareOutput();
static void SetMouthThroat(unsigned char mouth, unsigned char throat);

// 168=pitches
// 169=frequency1
// 170=frequency2
// 171=frequency3
// 172=amplitude1
// 173=amplitude2
// 174=amplitude3


static void Init()
{
	int i;
	SetMouthThroat( mouth, throat);

	bufferpos = 0;
	// TODO, check for free the memory, 10 seconds of output should be more than enough
//	buffer = malloc(22050*10);

	/*
	freq2data = &mem[45136];
	freq1data = &mem[45056];
	freq3data = &mem[45216];
	*/
	//pitches = &mem[43008];
	/*
	frequency1 = &mem[43264];
	frequency2 = &mem[43520];
	frequency3 = &mem[43776];
	*/
	/*
	amplitude1 = &mem[44032];
	amplitude2 = &mem[44288];
	amplitude3 = &mem[44544];
	*/
	//phoneme = &mem[39904];
	/*
	ampl1data = &mem[45296];
	ampl2data = &mem[45376];
	ampl3data = &mem[45456];
	*/

	for(i=0; i<256; i++)
	{
		stress[i] = 0;
		phonemeLength[i] = 0;
	}

	for(i=0; i<60; i++)
	{
		phonemeIndexOutput[i] = 0;
		stressOutput[i] = 0;
		phonemeLengthOutput[i] = 0;
	}
	phonemeindex[255] = 255; //to prevent buffer overflow // ML : changed from 32 to 255 to stop freezing with long inputs

}


static void (*outcb)(void *, unsigned char) = NULL;
static void *outcbdata = NULL;

//int Code39771()
static int SpeechMain( void (*cb)(void *, unsigned char), void *cbd )
{
  outcb = cb;
  outcbdata = cbd;
	Init();
	phonemeindex[255] = 32; //to prevent buffer overflow

	if (!Parser1()) return 0;
		Parser2();
	CopyStress();
	SetPhonemeLength();
	AdjustLengths();
	Code41240();
	do
	{
		phoneme_a = phonemeindex[phoneme_x];
		if (phoneme_a > 80)
		{
			phonemeindex[phoneme_x] = 255;
			break; // error: delete all behind it
		}
		phoneme_x++;
	} while (phoneme_x != 0);

	//pos39848:
	InsertBreath();

	//mem[40158] = 255;
	
	PrepareOutput();

	return 1;
}




//void Code48547()
static void PrepareOutput()
{
	phoneme_a = 0;
	phoneme_x = 0;
	phoneme_y = 0;

	//pos48551:
	while(1)
	{
		phoneme_a = phonemeindex[phoneme_x];
		if (phoneme_a == 255)
		{
			phoneme_a = 255;
			phonemeIndexOutput[phoneme_y] = 255;
			Render();
			return;
		}
		if (phoneme_a == 254)
		{
			phoneme_x++;
			int temp = phoneme_x;
			//mem[48546] = phoneme_x;
			phonemeIndexOutput[phoneme_y] = 255;
			Render();
			//phoneme_x = mem[48546];
			phoneme_x=(unsigned char)temp;
			phoneme_y = 0;
			continue;
		}

		if (phoneme_a == 0)
		{
			phoneme_x++;
			continue;
		}

		phonemeIndexOutput[phoneme_y] = phoneme_a;
		phonemeLengthOutput[phoneme_y] = phonemeLength[phoneme_x];
		stressOutput[phoneme_y] = stress[phoneme_x];
		phoneme_x++;
		phoneme_y++;
	}
}

//void Code48431()
static void InsertBreath()
{
	unsigned char mem54;
	unsigned char mem55;
	unsigned char index; //variable phoneme_y
	mem54 = 255;
	phoneme_x++;
	mem55 = 0;
	unsigned char mem66 = 0;
	while(1)
	{
		//pos48440:
		phoneme_x = mem66;
		index = phonemeindex[phoneme_x];
		if (index == 255) return;
		mem55 += phonemeLength[phoneme_x];

		if (mem55 < 232)
		{
			if (index != 254) // ML : Prevents an index out of bounds problem
			{
				phoneme_a = TABLE_ENTRY(flags2, index)&1;
				if(phoneme_a != 0)
				{
					phoneme_x++;
					mem55 = 0;
					Insert(phoneme_x, 254, mem59, 0);
					mem66++;
					mem66++;
					continue;
				}
			}
			if (index == 0) mem54 = phoneme_x;
			mem66++;
			continue;
		}
		phoneme_x = mem54;
		phonemeindex[phoneme_x] = 31;   // 'Q*' glottal stop
		phonemeLength[phoneme_x] = 4;
		stress[phoneme_x] = 0;
		phoneme_x++;
		mem55 = 0;
		Insert(phoneme_x, 254, mem59, 0);
		phoneme_x++;
		mem66 = phoneme_x;
	}

}

// Iterates through the phoneme buffer, copying the stress value from
// the following phoneme under the following circumstance:

//     1. The current phoneme is voiced, excluding plosives and fricatives
//     2. The following phoneme is voiced, excluding plosives and fricatives, and
//     3. The following phoneme is stressed
//
//  In those cases, the stress value+1 from the following phoneme is copied.
//
// For example, the word LOITER is represented as LOY5TER, with as stress
// of 5 on the diphtong OY. This routine will copy the stress value of 6 (5+1)
// to the L that precedes it.


//void Code41883()
static void CopyStress()
{
    // loop thought all the phonemes to be output
	unsigned char pos=0; //mem66
	while(1)
	{
        // get the phomene
		phoneme_y = phonemeindex[pos];

	    // exit at end of buffer
		if (phoneme_y == 255) return;

		// if CONSONANT_FLAG set, skip - only vowels get stress
		if ((TABLE_ENTRY(flags, phoneme_y) & 64) == 0) {pos++; continue;}
		// get the next phoneme
		phoneme_y = phonemeindex[pos+1];
		if (phoneme_y == 255) //prevent buffer overflow
		{
			pos++; continue;
		} else
		// if the following phoneme is a vowel, skip
		if ((TABLE_ENTRY(flags, phoneme_y) & 128) == 0)  {pos++; continue;}

        // get the stress value at the next position
		phoneme_y = stress[pos+1];

		// if next phoneme is not stressed, skip
		if (phoneme_y == 0)  {pos++; continue;}

		// if next phoneme is not a VOWEL OR ER, skip
		if ((phoneme_y & 128) != 0)  {pos++; continue;}

		// copy stress from prior phoneme to this one
		stress[pos] = phoneme_y+1;

		// advance pointer
		pos++;
	}

}


//void Code41014()
static void Insert(unsigned char position/*var57*/, unsigned char mem60, unsigned char inserted_stress, unsigned char mem58)
{
	int i;
	for(i=253; i >= position; i--) // ML : always keep last safe-guarding 255
	{
		phonemeindex[i+1] = phonemeindex[i];
		phonemeLength[i+1] = phonemeLength[i];
		stress[i+1] = stress[i];
	}

	phonemeindex[position] = mem60;
	phonemeLength[position] = inserted_stress;
	stress[position] = mem58;
	return;
}

// The input[] buffer contains a string of phonemes and stress markers along
// the lines of:
//
//     DHAX KAET IHZ AH5GLIY. <0x9B>
//
// The byte 0x9B marks the end of the buffer. Some phonemes are 2 bytes
// long, such as "DH" and "AX". Others are 1 byte long, such as "T" and "Z".
// There are also stress markers, such as "5" and ".".
//
// The first character of the phonemes are stored in the table TABLE_ENTRY(signInputTable1, ).
// The second character of the phonemes are stored in the table TABLE_ENTRY(signInputTable2, ).
// The stress characters are arranged in low to high stress order in TABLE_ENTRY(stressInputTable, ).
//
// The following process is used to parse the input[] buffer:
//
// Repeat until the <0x9B> character is reached:
//
//        First, a search is made for a 2 character match for phonemes that do not
//        end with the '*' (wildcard) character. On a match, the index of the phoneme
//        is added to phonemeIndex[] and the buffer position is advanced 2 bytes.
//
//        If this fails, a search is made for a 1 character match against all
//        phoneme names ending with a '*' (wildcard). If this succeeds, the
//        phoneme is added to phonemeIndex[] and the buffer position is advanced
//        1 byte.
//
//        If this fails, search for a 1 character match in the TABLE_ENTRY(stressInputTable, ).
//        If this succeeds, the stress value is placed in the last stress[] table
//        at the same index of the last added phoneme, and the buffer position is
//        advanced by 1 byte.
//
//        If this fails, return a 0.
//
// On success:
//
//    1. phonemeIndex[] will contain the index of all the phonemes.
//    2. The last index in phonemeIndex[] will be 255.
//    3. stress[] will contain the stress value for each phoneme

// input[] holds the string of phonemes, each two bytes wide
// TABLE_ENTRY(signInputTable1, ) holds the first character of each phoneme
// TABLE_ENTRY(signInputTable2, ) holds te second character of each phoneme
// phonemeIndex[] holds the indexes of the phonemes after parsing input[]
//
// The parser scans through the input[], finding the names of the phonemes
// by searching TABLE_ENTRY(signInputTable1, ) and TABLE_ENTRY(signInputTable2, ). On a match, it
// copies the index of the phoneme into the phonemeIndexTable[].
//
// The character <0x9B> marks the end of text in input[]. When it is reached,
// the index 255 is placed at the end of the phonemeIndexTable[], and the
// function returns with a 1 indicating success.
static int Parser1()
{
	int i;
	unsigned char sign1;
	unsigned char sign2;
	unsigned char position = 0;
	phoneme_x = 0;
	phoneme_a = 0;
	phoneme_y = 0;

	// CLEAR THE STRESS TABLE
	for(i=0; i<256; i++)
		stress[i] = 0;

  // THIS CODE MATCHES THE PHONEME LETTERS TO THE TABLE
	// pos41078:
	while(1)
	{
        // GET THE FIRST CHARACTER FROM THE PHONEME BUFFER
		sign1 = input[phoneme_x];
		// TEST FOR 155 (�) END OF LINE MARKER
		if (sign1 == 155)
		{
           // MARK ENDPOINT AND RETURN
			phonemeindex[position] = 255;      //mark endpoint
			// REACHED END OF PHONEMES, SO EXIT
			return 1;       //all ok
		}

		// GET THE NEXT CHARACTER FROM THE BUFFER
		phoneme_x++;
		sign2 = input[phoneme_x];

		// NOW sign1 = FIRST CHARACTER OF PHONEME, AND sign2 = SECOND CHARACTER OF PHONEME

       // TRY TO MATCH PHONEMES ON TWO TWO-CHARACTER NAME
       // IGNORE PHONEMES IN TABLE ENDING WITH WILDCARDS

       // SET INDEX TO 0
		phoneme_y = 0;
pos41095:

         // GET FIRST CHARACTER AT POSITION phoneme_y IN signInputTable
         // --> should change name to PhonemeNameTable1
		phoneme_a = TABLE_BYTE(signInputTable1, phoneme_y);

		// FIRST CHARACTER MATCHES?
		if (phoneme_a == sign1)
		{
           // GET THE CHARACTER FROM THE PhonemeSecondLetterTable
			phoneme_a = TABLE_BYTE(signInputTable2, phoneme_y);
			// NOT phoneme_a SPECIAL AND MATCHES SECOND CHARACTER?
			if ((phoneme_a != '*') && (phoneme_a == sign2))
			{
               // STORE THE INDEX OF THE PHONEME INTO THE phomeneIndexTable
				phonemeindex[position] = phoneme_y;

				// ADVANCE THE POINTER TO THE phonemeIndexTable
				position++;
				// ADVANCE THE POINTER TO THE phonemeInputBuffer
				phoneme_x++;

				// CONTINUE PARSING
				continue;
			}
		}

		// NO MATCH, TRY TO MATCH ON FIRST CHARACTER TO WILDCARD NAMES (ENDING WITH '*')

		// ADVANCE TO THE NEXT POSITION
		phoneme_y++;
		// IF NOT END OF TABLE, CONTINUE
		if (phoneme_y != 81) goto pos41095;

// REACHED END OF TABLE WITHOUT AN EXACT (2 CHARACTER) MATCH.
// THIS TIME, SEARCH FOR phoneme_a 1 CHARACTER MATCH AGAINST THE WILDCARDS

// RESET THE INDEX TO POINT TO THE START OF THE PHONEME NAME TABLE
		phoneme_y = 0;
pos41134:
// DOES THE PHONEME IN THE TABLE END WITH '*'?
		if (TABLE_BYTE(signInputTable2, phoneme_y)/*TABLE_ENTRY(signInputTable2, phoneme_y)*/ == '*')
		{
// DOES THE FIRST CHARACTER MATCH THE FIRST LETTER OF THE PHONEME
			if (TABLE_BYTE(signInputTable1, phoneme_y)/*]TABLE_ENTRY(signInputTable1, phoneme_y)*/ == sign1)
			{
                // SAVE THE POSITION AND MOVE AHEAD
				phonemeindex[position] = phoneme_y;

				// ADVANCE THE POINTER
				position++;

				// CONTINUE THROUGH THE LOOP
				continue;
			}
		}
		phoneme_y++;
		if (phoneme_y != 81) goto pos41134; //81 is size of PHONEME NAME table

// FAILED TO MATCH WITH phoneme_a WILDCARD. ASSUME THIS IS phoneme_a STRESS
// CHARACTER. SEARCH THROUGH THE STRESS TABLE

        // SET INDEX TO POSITION 8 (END OF STRESS TABLE)
		phoneme_y = 8;

       // WALK BACK THROUGH TABLE LOOKING FOR phoneme_a MATCH
		while( (sign1 != TABLE_BYTE(stressInputTable, phoneme_y)/*TABLE_ENTRY(stressInputTable, phoneme_y)*/) && (phoneme_y>0))
		{
  // DECREMENT INDEX
			phoneme_y--;
		}

        // REACHED THE END OF THE SEARCH WITHOUT BREAKING OUT OF LOOP?
		if (phoneme_y == 0)
		{
			//mem[39444] = phoneme_x;
			//41181: JSR 42043 //Error
           // FAILED TO MATCH ANYTHING, RETURN 0 ON FAILURE
			return 0;
		}
// SET THE STRESS FOR THE PRIOR PHONEME
		stress[position-1] = phoneme_y;
	} //while
}




//change phonemelength depedendent on stress
//void Code41203()
static void SetPhonemeLength()
{
	unsigned char stress_value;
	int position = 0;
	while(phonemeindex[position] != 255 )
	{
		stress_value = stress[position];
		//41218: BMI 41229
		if ((stress_value == 0) || ((stress_value&128) != 0))
		{
			phonemeLength[position] = TABLE_BYTE(phonemeLengthTable, phonemeindex[position]);
		} else
		{
			phonemeLength[position] = TABLE_BYTE(phonemeStressedLengthTable, phonemeindex[position]);
		}
		position++;
	}
}


static void Code41240()
{
	unsigned char pos=0;

	while(phonemeindex[pos] != 255)
	{
		unsigned char index; //register AC
		phoneme_x = pos;
		index = phonemeindex[pos];
		if ((TABLE_ENTRY(flags, index)&2) == 0)
		{
			pos++;
			continue;
		} else
		if ((TABLE_ENTRY(flags, index)&1) == 0)
		{
			Insert(pos+1, index+1, TABLE_BYTE(phonemeLengthTable, index+1), stress[pos]);
			Insert(pos+2, index+2, TABLE_BYTE(phonemeLengthTable, index+2), stress[pos]);
			pos += 3;
			continue;
		}

		do
		{
			phoneme_x++;
			phoneme_a = phonemeindex[phoneme_x];
		} while(phoneme_a==0);

		if (phoneme_a != 255)
		{
			if ((TABLE_ENTRY(flags, phoneme_a) & 8) != 0)  {pos++; continue;}
			if ((phoneme_a == 36) || (phoneme_a == 37)) {pos++; continue;} // '/H' '/phoneme_x'
		}

		Insert(pos+1, index+1, TABLE_BYTE(phonemeLengthTable, index+1), stress[pos]);
		Insert(pos+2, index+2, TABLE_BYTE(phonemeLengthTable, index+2), stress[pos]);
		pos += 3;
	};

}

// Rewrites the phonemes using the following rules:
//
//       <DIPHTONG ENDING WITH WX> -> <DIPHTONG ENDING WITH WX> WX
//       <DIPHTONG NOT ENDING WITH WX> -> <DIPHTONG NOT ENDING WITH WX> YX
//       UL -> AX L
//       UM -> AX M
//       <STRESSED VOWEL> <SILENCE> <STRESSED VOWEL> -> <STRESSED VOWEL> <SILENCE> Q <VOWEL>
//       T R -> CH R
//       D R -> J R
//       <VOWEL> R -> <VOWEL> RX
//       <VOWEL> L -> <VOWEL> LX
//       G S -> G Z
//       K <VOWEL OR DIPHTONG NOT ENDING WITH IY> -> KX <VOWEL OR DIPHTONG NOT ENDING WITH IY>
//       G <VOWEL OR DIPHTONG NOT ENDING WITH IY> -> GX <VOWEL OR DIPHTONG NOT ENDING WITH IY>
//       S P -> S B
//       S T -> S D
//       S K -> S G
//       S KX -> S GX
//       <ALVEOLAR> UW -> <ALVEOLAR> UX
//       CH -> CH CH' (CH requires two phonemes to represent it)
//       J -> J J' (J requires two phonemes to represent it)
//       <UNSTRESSED VOWEL> T <PAUSE> -> <UNSTRESSED VOWEL> DX <PAUSE>
//       <UNSTRESSED VOWEL> D <PAUSE>  -> <UNSTRESSED VOWEL> DX <PAUSE>


//void Code41397()
static void Parser2()
{
	unsigned char pos = 0; //mem66;
	unsigned char mem58 = 0;


  // Loop through phonemes
	while(1)
	{
// SET phoneme_x TO THE CURRENT POSITION
		phoneme_x = pos;
// GET THE PHONEME AT THE CURRENT POSITION
		phoneme_a = phonemeindex[pos];

// DEBUG: Print phoneme and index

// Is phoneme pause?
		if (phoneme_a == 0)
		{
// Move ahead to the
			pos++;
			continue;
		}

// If end of phonemes flag reached, exit routine
		if (phoneme_a == 255) return;

// Copy the current phoneme index to phoneme_y
		phoneme_y = phoneme_a;

// RULE:
//       <DIPHTONG ENDING WITH WX> -> <DIPHTONG ENDING WITH WX> WX
//       <DIPHTONG NOT ENDING WITH WX> -> <DIPHTONG NOT ENDING WITH WX> YX
// Example: OIL, COW


// Check for DIPHTONG
		if ((TABLE_ENTRY(flags, phoneme_a) & 16) == 0) goto pos41457;

// Not a diphthong. Get the stress
		mem58 = stress[pos];

// End in IY sound?
		phoneme_a = TABLE_ENTRY(flags, phoneme_y) & 32;

// If ends with IY, use YX, else use WX
		if (phoneme_a == 0) phoneme_a = 20; else phoneme_a = 21;    // 'WX' = 20 'YX' = 21
		//pos41443:
// Insert at WX or YX following, copying the stress

		Insert(pos+1, phoneme_a, mem59, mem58);
		phoneme_x = pos;
// Jump to ???
		goto pos41749;



pos41457:

// RULE:
//       UL -> AX L
// Example: MEDDLE

// Get phoneme
		phoneme_a = phonemeindex[phoneme_x];
// Skip this rule if phoneme is not UL
		if (phoneme_a != 78) goto pos41487;  // 'UL'
		phoneme_a = 24;         // 'L'                 //change 'UL' to 'AX L'


pos41466:
// Get current phoneme stress
		mem58 = stress[phoneme_x];

// Change UL to AX
		phonemeindex[phoneme_x] = 13;  // 'AX'
// Perform insert. Note code below may jump up here with different values
		Insert(phoneme_x+1, phoneme_a, mem59, mem58);
		pos++;
// Move to next phoneme
		continue;

pos41487:

// RULE:
//       UM -> AX M
// Example: ASTRONOMY

// Skip rule if phoneme != UM
		if (phoneme_a != 79) goto pos41495;   // 'UM'
		// Jump up to branch - replaces current phoneme with AX and continues
		phoneme_a = 27; // 'M'  //change 'UM' to  'AX M'
		goto pos41466;
pos41495:

// RULE:
//       UN -> AX N
// Example: FUNCTION


// Skip rule if phoneme != UN
		if (phoneme_a != 80) goto pos41503; // 'UN'

		// Jump up to branch - replaces current phoneme with AX and continues
		phoneme_a = 28;         // 'N' //change UN to 'AX N'
		goto pos41466;
pos41503:

// RULE:
//       <STRESSED VOWEL> <SILENCE> <STRESSED VOWEL> -> <STRESSED VOWEL> <SILENCE> Q <VOWEL>
// EXAMPLE: AWAY EIGHT

		phoneme_y = phoneme_a;
// VOWEL set?
		phoneme_a = TABLE_ENTRY(flags, phoneme_a) & 128;

// Skip if not a vowel
		if (phoneme_a != 0)
		{
// Get the stress
			phoneme_a = stress[phoneme_x];

// If stressed...
			if (phoneme_a != 0)
			{
// Get the following phoneme
				phoneme_x++;
				phoneme_a = phonemeindex[phoneme_x];
// If following phoneme is a pause

				if (phoneme_a == 0)
				{
// Get the phoneme following pause
					phoneme_x++;
					phoneme_y = phonemeindex[phoneme_x];

// Check for end of buffer flag
					if (phoneme_y == 255) //buffer overflow
// ??? Not sure about these flags
     					phoneme_a = 65&128;
					else
// And VOWEL flag to current phoneme's flags
     					phoneme_a = TABLE_ENTRY(flags, phoneme_y) & 128;

// If following phonemes is not a pause
					if (phoneme_a != 0)
					{
// If the following phoneme is not stressed
						phoneme_a = stress[phoneme_x];
						if (phoneme_a != 0)
						{
// Insert a glottal stop and move forward
							// 31 = 'Q'
							Insert(phoneme_x, 31, mem59, 0);
							pos++;
							continue;
						}
					}
				}
			}
		}


// RULES FOR PHONEMES BEFORE R
//        T R -> CH R
// Example: TRACK


// Get current position and phoneme
		phoneme_x = pos;
		phoneme_a = phonemeindex[pos];
		if (phoneme_a != 23) goto pos41611;     // 'R'

// Look at prior phoneme
		phoneme_x--;
		phoneme_a = phonemeindex[pos-1];
		//pos41567:
		if (phoneme_a == 69)                    // 'T'
		{
// Change T to CH
			phonemeindex[pos-1] = 42;
			goto pos41779;
		}


// RULES FOR PHONEMES BEFORE R
//        D R -> J R
// Example: DRY

// Prior phonemes D?
		if (phoneme_a == 57)                    // 'D'
		{
// Change D to J
			phonemeindex[pos-1] = 44;
			goto pos41788;
		}

// RULES FOR PHONEMES BEFORE R
//        <VOWEL> R -> <VOWEL> RX
// Example: ART


// If vowel flag is set change R to RX
		phoneme_a = TABLE_ENTRY(flags, phoneme_a) & 128;
		if (phoneme_a != 0) phonemeindex[pos] = 18;  // 'RX'

// continue to next phoneme
		pos++;
		continue;

pos41611:

// RULE:
//       <VOWEL> L -> <VOWEL> LX
// Example: ALL

// Is phoneme L?
		if (phoneme_a == 24)    // 'L'
		{
// If prior phoneme does not have VOWEL flag set, move to next phoneme
			if ((TABLE_ENTRY(flags, phonemeindex[pos-1]) & 128) == 0) {pos++; continue;}
// Prior phoneme has VOWEL flag set, so change L to LX and move to next phoneme
			phonemeindex[phoneme_x] = 19;     // 'LX'
			pos++;
			continue;
		}

// RULE:
//       G S -> G Z
//
// Can't get to fire -
//       1. The G -> GX rule intervenes
//       2. Reciter already replaces GS -> GZ

// Is current phoneme S?
		if (phoneme_a == 32)    // 'S'
		{
// If prior phoneme is not G, move to next phoneme
			if (phonemeindex[pos-1] != 60) {pos++; continue;}
// Replace S with Z and move on
			phonemeindex[pos] = 38;    // 'Z'
			pos++;
			continue;
		}

// RULE:
//             K <VOWEL OR DIPHTONG NOT ENDING WITH IY> -> KX <VOWEL OR DIPHTONG NOT ENDING WITH IY>
// Example: COW

// Is current phoneme K?
		if (phoneme_a == 72)    // 'K'
		{
// Get next phoneme
			phoneme_y = phonemeindex[pos+1];
// If at end, replace current phoneme with KX
			if (phoneme_y == 255) phonemeindex[pos] = 75; // ML : prevents an index out of bounds problem
			else
			{
// VOWELS AND DIPHTONGS ENDING WITH IY SOUND flag set?
				phoneme_a = TABLE_ENTRY(flags, phoneme_y) & 32;
// Replace with KX
				if (phoneme_a == 0) phonemeindex[pos] = 75;  // 'KX'
			}
		}
		else

// RULE:
//             G <VOWEL OR DIPHTONG NOT ENDING WITH IY> -> GX <VOWEL OR DIPHTONG NOT ENDING WITH IY>
// Example: GO


// Is character a G?
		if (phoneme_a == 60)   // 'G'
		{
// Get the following character
			unsigned char index = phonemeindex[pos+1];

// At end of buffer?
			if (index == 255) //prevent buffer overflow
			{
				pos++; continue;
			}
			else
// If diphtong ending with YX, move continue processing next phoneme
			if ((TABLE_ENTRY(flags, index) & 32) != 0) {pos++; continue;}
// replace G with GX and continue processing next phoneme
			phonemeindex[pos] = 63; // 'GX'
			pos++;
			continue;
		}

// RULE:
//      S P -> S B
//      S T -> S D
//      S K -> S G
//      S KX -> S GX
// Examples: SPY, STY, SKY, SCOWL

		phoneme_y = phonemeindex[pos];
		//pos41719:
// Replace with softer version?
		phoneme_a = TABLE_ENTRY(flags, phoneme_y) & 1;
		if (phoneme_a == 0) goto pos41749;
		phoneme_a = phonemeindex[pos-1];
		if (phoneme_a != 32)    // 'S'
		{
			phoneme_a = phoneme_y;
			goto pos41812;
		}
		// Replace with softer version
		phonemeindex[pos] = phoneme_y-12;
		pos++;
		continue;


pos41749:

// RULE:
//      <ALVEOLAR> UW -> <ALVEOLAR> UX
//
// Example: NEW, DEW, SUE, ZOO, THOO, TOO

//       UW -> UX

		phoneme_a = phonemeindex[phoneme_x];
		if (phoneme_a == 53)    // 'UW'
		{
// ALVEOLAR flag set?
			phoneme_y = phonemeindex[phoneme_x-1];
			phoneme_a = TABLE_ENTRY(flags2, phoneme_y) & 4;
// If not set, continue processing next phoneme
			if (phoneme_a == 0) {pos++; continue;}
			phonemeindex[phoneme_x] = 16;
			pos++;
			continue;
		}
pos41779:

// RULE:
//       CH -> CH CH' (CH requires two phonemes to represent it)
// Example: CHEW

		if (phoneme_a == 42)    // 'CH'
		{
			//        pos41783:
			Insert(phoneme_x+1, phoneme_a+1, mem59, stress[phoneme_x]);
			pos++;
			continue;
		}

pos41788:

// RULE:
//       J -> J J' (J requires two phonemes to represent it)
// Example: JAY


		if (phoneme_a == 44) // 'J'
		{
			Insert(phoneme_x+1, phoneme_a+1, mem59, stress[phoneme_x]);
			pos++;
			continue;
		}

// Jump here to continue
pos41812:

// RULE: Soften T following vowel
// NOTE: This rule fails for cases such as "ODD"
//       <UNSTRESSED VOWEL> T <PAUSE> -> <UNSTRESSED VOWEL> DX <PAUSE>
//       <UNSTRESSED VOWEL> D <PAUSE>  -> <UNSTRESSED VOWEL> DX <PAUSE>
// Example: PARTY, TARDY


// Past this point, only process if phoneme is T or D

		if (phoneme_a != 69)    // 'T'
		if (phoneme_a != 57) {pos++; continue;}       // 'D'
		//pos41825:


// If prior phoneme is not a vowel, continue processing phonemes
		if ((TABLE_ENTRY(flags, phonemeindex[phoneme_x-1]) & 128) == 0) {pos++; continue;}

// Get next phoneme
		phoneme_x++;
		phoneme_a = phonemeindex[phoneme_x];
		//pos41841
// Is the next phoneme a pause?
		if (phoneme_a != 0)
		{
// If next phoneme is not a pause, continue processing phonemes
			if ((TABLE_ENTRY(flags, phoneme_a) & 128) == 0) {pos++; continue;}
// If next phoneme is stressed, continue processing phonemes
// FIXME: How does a pause get stressed?
			if (stress[phoneme_x] != 0) {pos++; continue;}
//pos41856:
// Set phonemes to DX
		phonemeindex[pos] = 30;       // 'DX'
		} else
		{
			phoneme_a = phonemeindex[phoneme_x+1];
			if (phoneme_a == 255) //prevent buffer overflow
				phoneme_a = 65 & 128;
			else
// Is next phoneme a vowel or ER?
				phoneme_a = TABLE_ENTRY(flags, phoneme_a) & 128;
			if (phoneme_a != 0) phonemeindex[pos] = 30;  // 'DX'
		}

		pos++;

	} // while
}


// Applies various rules that adjust the lengths of phonemes
//
//         Lengthen <FRICATIVE> or <VOICED> between <VOWEL> and <PUNCTUATION> by 1.5
//         <VOWEL> <RX | LX> <CONSONANT> - decrease <VOWEL> length by 1
//         <VOWEL> <UNVOICED PLOSIVE> - decrease vowel by 1/8th
//         <VOWEL> <UNVOICED CONSONANT> - increase vowel by 1/2 + 1
//         <NASAL> <STOP CONSONANT> - set nasal = 5, consonant = 6
//         <VOICED STOP CONSONANT> {optional silence} <STOP CONSONANT> - shorten both to 1/2 + 1
//         <LIQUID CONSONANT> <DIPHTONG> - decrease by 2


//void Code48619()
static void AdjustLengths()
{

    // LENGTHEN VOWELS PRECEDING PUNCTUATION
    //
    // Search for punctuation. If found, back up to the first vowel, then
    // process all phonemes between there and up to (but not including) the punctuation.
    // If any phoneme is found that is a either a fricative or voiced, the duration is
    // increased by (length * 1.5) + 1

    // loop index
	phoneme_x = 0;
	unsigned char index;

    // iterate through the phoneme list
	unsigned char loopIndex=0;
	while(1)
	{
        // get a phoneme
		index = phonemeindex[phoneme_x];

		// exit loop if end on buffer token
		if (index == 255) break;

		// not punctuation?
		if((TABLE_ENTRY(flags2, index) & 1) == 0)
		{
            // skip
			phoneme_x++;
			continue;
		}

		// hold index
		loopIndex = phoneme_x;

		// Loop backwards from this point
pos48644:

        // back up one phoneme
		phoneme_x--;

		// stop once the beginning is reached
		if(phoneme_x == 0) break;

		// get the preceding phoneme
		index = phonemeindex[phoneme_x];

		if (index != 255) //inserted to prevent access overrun
		if((TABLE_ENTRY(flags, index) & 128) == 0) goto pos48644; // if not a vowel, continue looping

		//pos48657:
		do
		{
            // test for vowel
			index = phonemeindex[phoneme_x];

			if (index != 255)//inserted to prevent access overrun
			// test for fricative/unvoiced or not voiced
			if(((TABLE_ENTRY(flags2, index) & 32) == 0) || ((TABLE_ENTRY(flags, index) & 4) != 0))     //nochmal �berpr�fen
			{
				//phoneme_a = TABLE_ENTRY(flags, phoneme_y) & 4;
				//if(phoneme_a == 0) goto pos48688;

                // get the phoneme length
				phoneme_a = phonemeLength[phoneme_x];

				// change phoneme length to (length * 1.5) + 1
				phoneme_a = (unsigned char)((phoneme_a >> 1) + phoneme_a + 1);

				phonemeLength[phoneme_x] = phoneme_a;


			}
            // keep moving forward
			phoneme_x++;
		} while (phoneme_x != loopIndex);
		//	if (phoneme_x != loopIndex) goto pos48657;
		phoneme_x++;
	}  // while

    // Similar to the above routine, but shorten vowels under some circumstances

    // Loop throught all phonemes
	loopIndex = 0;
	//pos48697

	while(1)
	{
        // get a phoneme
		phoneme_x = loopIndex;
		index = phonemeindex[phoneme_x];

		// exit routine at end token
		if (index == 255) return;

		// vowel?
		phoneme_a = TABLE_ENTRY(flags, index) & 128;
		if (phoneme_a != 0)
		{
            // get next phoneme
			phoneme_x++;
			index = phonemeindex[phoneme_x];

			// get flags
			if (index == 255)
			mem56 = 65; // use if end marker
			else
			mem56 = TABLE_ENTRY(flags, index);

            // not a consonant
			if ((TABLE_ENTRY(flags, index) & 64) == 0)
			{
                // RX or LX?
				if ((index == 18) || (index == 19))  // 'RX' & 'LX'
				{
                    // get the next phoneme
					phoneme_x++;
					index = phonemeindex[phoneme_x];

					// next phoneme a consonant?
					if ((TABLE_ENTRY(flags, index) & 64) != 0) {
                        // RULE: <VOWEL> RX | LX <CONSONANT>



                        // decrease length of vowel by 1 frame
    					phonemeLength[loopIndex]--;


                    }
                    // move ahead
					loopIndex++;
					continue;
				}
				// move ahead
				loopIndex++;
				continue;
			}


			// Got here if not <VOWEL>

            // not voiced
			if ((mem56 & 4) == 0)
			{

                 // Unvoiced
                 // *, .*, ?*, ,*, -*, DX, S*, SH, F*, TH, /H, /phoneme_x, CH, P*, T*, K*, KX

                // not an unvoiced plosive?
				if((mem56 & 1) == 0) {
                    // move ahead
                    loopIndex++;
                    continue;
                }

                // P*, T*, K*, KX


                // RULE: <VOWEL> <UNVOICED PLOSIVE>
                // <VOWEL> <P*, T*, K*, KX>

                // move back
				phoneme_x--;


                // decrease length by 1/8th
				mem56 = phonemeLength[phoneme_x] >> 3;
				phonemeLength[phoneme_x] -= mem56;


                // move ahead
				loopIndex++;
				continue;
			}

            // RULE: <VOWEL> <VOICED CONSONANT>
            // <VOWEL> <WH, R*, L*, W*, phoneme_y*, M*, N*, NX, DX, Q*, Z*, ZH, V*, DH, J*, B*, D*, G*, GX>


            // decrease length
			phoneme_a = phonemeLength[phoneme_x-1];
			phonemeLength[phoneme_x-1] = (unsigned char)((phoneme_a >> 2) + phoneme_a + 1);     // 5/4*phoneme_a + 1


            // move ahead
			loopIndex++;
			continue;

		}


        // WH, R*, L*, W*, phoneme_y*, M*, N*, NX, Q*, Z*, ZH, V*, DH, J*, B*, D*, G*, GX

//pos48821:

        // RULE: <NASAL> <STOP CONSONANT>
        //       Set punctuation length to 6
        //       Set stop consonant length to 5

        // nasal?
        if((TABLE_ENTRY(flags2, index) & 8) != 0)
        {

            // M*, N*, NX,

            // get the next phoneme
            phoneme_x++;
            index = phonemeindex[phoneme_x];

            // end of buffer?
            if (index == 255)
               phoneme_a = 65&2;  //prevent buffer overflow
            else
                phoneme_a = TABLE_ENTRY(flags, index) & 2; // check for stop consonant


            // is next phoneme a stop consonant?
            if (phoneme_a != 0)

               // B*, D*, G*, GX, P*, T*, K*, KX

            {

                // set stop consonant length to 6
                phonemeLength[phoneme_x] = 6;

                // set nasal length to 5
                phonemeLength[phoneme_x-1] = 5;


            }
            // move to next phoneme
            loopIndex++;
            continue;
        }


        // WH, R*, L*, W*, phoneme_y*, Q*, Z*, ZH, V*, DH, J*, B*, D*, G*, GX

        // RULE: <VOICED STOP CONSONANT> {optional silence} <STOP CONSONANT>
        //       Shorten both to (length/2 + 1)

        // (voiced) stop consonant?
        if((TABLE_ENTRY(flags, index) & 2) != 0)
        {
            // B*, D*, G*, GX

            // move past silence
            do
            {
                // move ahead
                phoneme_x++;
                index = phonemeindex[phoneme_x];
            } while(index == 0);


            // check for end of buffer
            if (index == 255) //buffer overflow
            {
                // ignore, overflow code
                if ((65 & 2) == 0) {loopIndex++; continue;}
            } else if ((TABLE_ENTRY(flags, index) & 2) == 0) {
                // if another stop consonant, move ahead
                loopIndex++;
                continue;
            }

            // RULE: <UNVOICED STOP CONSONANT> {optional silence} <STOP CONSONANT>
            // shorten the prior phoneme length to (length/2 + 1)
            phonemeLength[phoneme_x] = (phonemeLength[phoneme_x] >> 1) + 1;
            phoneme_x = loopIndex;

            // also shorten this phoneme length to (length/2 +1)
            phonemeLength[loopIndex] = (phonemeLength[loopIndex] >> 1) + 1;



            // move ahead
            loopIndex++;
            continue;
        }


        // WH, R*, L*, W*, phoneme_y*, Q*, Z*, ZH, V*, DH, J*, **,

        // RULE: <VOICED NON-VOWEL> <DIPHTONG>
        //       Decrease <DIPHTONG> by 2

        // liquic consonant?
        if ((TABLE_ENTRY(flags2, index) & 16) != 0)
        {
            // R*, L*, W*, phoneme_y*

            // get the prior phoneme
            index = phonemeindex[phoneme_x-1];

            // prior phoneme a stop consonant>
            if((TABLE_ENTRY(flags, index) & 2) != 0)
                             // Rule: <LIQUID CONSONANT> <DIPHTONG>


             // decrease the phoneme length by 2 frames (20 ms)
             phonemeLength[phoneme_x] -= 2;

         }

         // move to next phoneme
         loopIndex++;
         continue;
    }
//            goto pos48701;
}

// -------------------------------------------------------------------------
// ML : Code47503 is division with remainder, and mem50 gets the sign
#undef input
#undef stress
#undef phonemeLength
#undef phonemeindex
#undef phonemeIndexOutput
#undef stressOutput
#undef phonemeLengthOutput
