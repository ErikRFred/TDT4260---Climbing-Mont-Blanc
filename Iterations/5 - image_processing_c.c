#include <math.h>
#include <string.h>
#include <stdlib.h>

#include <omp.h>
#include <assert.h>

#include "ppm.h"

// Image from:
// http://7-themes.com/6971875-funny-flowers-pictures.html


/* Function that performs the entire blur
   Includes:
  - Blurring all color channels
  - Does all 5 iterations of the blur process
  - Has eliminated the need for AccurateImage and AccuratePixel
*/
void blurImagev2(PPMImage *imageIn, int size, double **buffs)
{
	for (int i = 0; i < 5; i++) // original blurs every image five times
	{
		for (int senterY = 0; senterY < imageIn->y; senterY++)
		{
			for (int senterX = 0; senterX < imageIn->x; senterX++)
			{
				double sumRed   = 0;
				double sumGreen = 0;
				double sumBlue  = 0;
				// magic number computation
				int countIncluded = 0;
				for (int x = -size; x <= size; x++) 
				{
					for (int y = -size; y <= size; y++) 
					{
						int currentX = senterX + x;
						int currentY = senterY + y;

						// ensure we are within image borders
						if ((currentX < 0) || (currentX >= imageIn->x))
						{
							continue;
						}
						if ((currentY < 0) || (currentY >= imageIn->y))
						{
							continue;
						}

						// now we get going
						int offsetOfThePixel = (imageIn->x * currentY + currentX);

						// has to use original values at first iteration
						if (i == 0)
						{
							sumRed   += imageIn->data[offsetOfThePixel].red;
							sumGreen += imageIn->data[offsetOfThePixel].green;
							sumBlue  += imageIn->data[offsetOfThePixel].blue;
						} else {
							sumRed   += buffs[1][offsetOfThePixel * 3];
							sumGreen += buffs[1][offsetOfThePixel * 3 + 1];
							sumBlue  += buffs[1][offsetOfThePixel * 3 + 2];
						}

						countIncluded++;
					}
				}

				/* calculate final value of pixel
				   Put it in on the buffer images*/

				int offsetOfThePixel = (imageIn->x * senterY + senterX);

				buffs[0][offsetOfThePixel * 3]    = sumRed / countIncluded;
				buffs[0][offsetOfThePixel *3 + 1] = sumGreen / countIncluded;
				buffs[0][offsetOfThePixel *3 + 2] = sumBlue / countIncluded;
			}
		}

		// swap buffer images
		double *tmp = buffs[0];
		buffs[0]   = buffs[1];
		buffs[1]   = tmp;
	}
}

/* Function that performs the entire blur
   Includes:
  - Blurring all color channels
  - Does all 5 iterations of the blur process
  - Has eliminated the need for AccurateImage and AccuratePixel
  - Uses OpenMP for multithreading
*/
void blurImagev3(PPMImage *imageIn, int size, double **buffs)
{
	for (int i = 0; i < 5; i++) // original blurs every image five times
	{
		#pragma omp parallel for collapse(2) schedule(static)
		for (int senterY = 0; senterY < imageIn->y; senterY++)
		{
			for (int senterX = 0; senterX < imageIn->x; senterX++)
			{
				double sumRed   = 0;
				double sumGreen = 0;
				double sumBlue  = 0;
				// magic number computation
				int countIncluded = 0;
				
				for (int x = -size; x <= size; x++) 
				{
					for (int y = -size; y <= size; y++) 
					{
						int currentX = senterX + x;
						int currentY = senterY + y;

						// ensure we are within image borders
						if ((currentX < 0) || (currentX >= imageIn->x))
						{
							continue;
						}
						if ((currentY < 0) || (currentY >= imageIn->y))
						{
							continue;
						}

						// now we get going
						int offsetOfThePixel = (imageIn->x * currentY + currentX);

						// has to use original values at first iteration
						if (i == 0)
						{
							sumRed   += imageIn->data[offsetOfThePixel].red;
							sumGreen += imageIn->data[offsetOfThePixel].green;
							sumBlue  += imageIn->data[offsetOfThePixel].blue;
						} else {
							sumRed   += buffs[1][offsetOfThePixel * 3];
							sumGreen += buffs[1][offsetOfThePixel * 3 + 1];
							sumBlue  += buffs[1][offsetOfThePixel * 3 + 2];
						}

						countIncluded++;
					}
				}

				/* calculate final value of pixel
				   Put it in on the buffer images*/

				int offsetOfThePixel = (imageIn->x * senterY + senterX);

				buffs[0][offsetOfThePixel * 3]    = sumRed / countIncluded;
				buffs[0][offsetOfThePixel *3 + 1] = sumGreen / countIncluded;
				buffs[0][offsetOfThePixel *3 + 2] = sumBlue / countIncluded;
			}
		}

		// swap buffer images
		double *tmp = buffs[0];
		buffs[0]   = buffs[1];
		buffs[1]   = tmp;
	}
}

/*Takes one color of single pixel, and the two pictures.
  Caller is responsible for keeping track of which buffer has largest blur*/
static void imageDifferenceSingleChannel(unsigned char *pixel, double large, double small) {
	double value = large - small;

	if (value > 255)
	{
		*pixel = 255;
	} else if (value < -1.0)
	{
		value = 257.0 + value;
		if (value > 255)
		{
			*pixel = 255;
		} else
		{
			*pixel = floor(value);
		}
	} else if (value > -1.0 && value < 0.0)
	{
		*pixel = 0;
	} else
	{
		*pixel = floor(value);
	}

}

void imageDifferencev3(PPMImage *result, double **images) {

	#pragma omp parallel for schedule(static)
	for (int i = 0; i < result->x * result->y; i++)
	{
		imageDifferenceSingleChannel(&result->data[i].red,   images[1][i*3],      images[2][i*3]);
		imageDifferenceSingleChannel(&result->data[i].green, images[1][i*3 + 1],  images[2][i*3 + 1]);
		imageDifferenceSingleChannel(&result->data[i].blue,  images[1][i*3 + 2],  images[2][i*3 + 2]);
	}
}

void imageDifferencev4(PPMImage *result, double *largeImage, double*smallImage) {

	#pragma omp parallel for schedule(static)
	for (int i = 0; i < result->x * result->y; i++)
	{
		imageDifferenceSingleChannel(&result->data[i].red,   largeImage[i*3],      smallImage[i*3]);
		imageDifferenceSingleChannel(&result->data[i].green, largeImage[i*3 + 1],  smallImage[i*3 + 1]);
		imageDifferenceSingleChannel(&result->data[i].blue,  largeImage[i*3 + 2],  smallImage[i*3 + 2]);
	}
}

// generates all output images using blur and diff functions
void generateImages(PPMImage *image, PPMImage **results, double *(*images)[2]) {
	#pragma omp parallel
	{
		#pragma omp single
		{
			// generate all sizes in parallel
			#pragma omp task
			blurImagev2(image, 2, images[0]);
			#pragma omp task
			blurImagev2(image, 3, images[1]);
			#pragma omp task
			blurImagev2(image, 5, images[2]);
			#pragma omp task
			blurImagev2(image, 8, images[3]);
		}
	}
	#pragma omp parallel
	{
		#pragma omp single
		{
			#pragma omp task
			imageDifferencev4(results[0], images[1][1], images[0][1]);
			#pragma omp task
			imageDifferencev4(results[1], images[2][1], images[1][1]);
			#pragma omp task
			imageDifferencev4(results[2], images[3][1], images[2][1]);
		}
	}
}

int main(int argc, char** argv) {
    // read image
    PPMImage *image;
    // select where to read the image from
    if(argc > 1) {
        // from file for debugging (with argument)
        image = readPPM("flower.ppm");
    } else {
        // from stdin for cmb
        image = readStreamPPM(stdin);
	}

	// each image has x * y pixels with 3 colors in every pixel, and we need three pointers
	double *images[4][2];
	for (int i = 0; i < 4; i++)
	{
		images[i][0] = malloc(sizeof(double) * image->x * 3 * image->y * 2);
		images[i][1] = images[i][0] + image->x * image->y * 3;
	}

	PPMImage **results = malloc(sizeof(PPMImage*) * 3);
	for (int i = 0; i < 3; i++)
	{
		results[i] = malloc(sizeof(PPMImage));
		results[i]->x = image->x;
		results[i]->y = image->y;
		results[i]->data = malloc(sizeof(PPMPixel) * image->x * image->y);
	}

	generateImages(image, results, images);

	if (argc > 1) 
	{
		writePPM("flower_tiny.ppm", results[0]);
	} else 
	{
		writeStreamPPM(stdout, results[0]);
	}

	if (argc > 1) 
	{
		writePPM("flower_small.ppm", results[1]);
	} else 
	{
		writeStreamPPM(stdout, results[1]);
	}


	if (argc > 1) 
	{
		writePPM("flower_medium.ppm", results[2]);
	} else 
	{
		writeStreamPPM(stdout, results[2]);
	}
	
}


/*Old main:
int main(int argc, char** argv) {
    // read image
    global PPMImage *image;
    // select where to read the image from
    if(argc > 1) {
        // from file for debugging (with argument)
        image = readPPM("flower.ppm");
    } else {
        // from stdin for cmb
        image = readStreamPPM(stdin);
	}

	// each image has x * y pixels with 3 colors in every pixel, and we need three pointers
	double *images[3];
	images[i][0] = malloc(sizeof(double) * image->x * 3 * image->y * 3);
	images[i][1] = images[0] + image->x * image->y * 3;
	images[2] = images[1] + image->x * image->y * 3;

	// TODO: Make two image buffers. parallelise blurring:
	/* -run blur on tiny and small in parallel
	   -run blur on medium and large in parallel
	   -generate all three result images in parallel
	

	// we need somewhere to store the result

	PPMImage *result = malloc(sizeof(PPMImage));
	result->x = image->x;
	result->y = image->y;
	result->data = malloc(sizeof(PPMPixel) * image->x * image->y);
	
	// Process the tiny case:
	blurImagev3(image, 2, images); // use images[0:1] to make tiny

	//put tiny image into images[2]
	double *tmp = images[2];
	images[2] = images[1];
	images[1] = tmp;
	blurImagev3(image, 3, images); // make small image in 1

	// blurred images now lie in images[0:1] tiny in 0, and small in 1
	imageDifferencev3(result, images);

	if (argc > 1) 
	{
		writePPM("flower_tiny.ppm", result);
	} else 
	{
		writeStreamPPM(stdout, result);
	}

	// image is yet to be changed. We can therefore put small in images[0]
	// and then calculate medium in images[1]

	tmp = images[2];
	images[2]   = images[1];
	images[1]   = tmp;

	blurImagev3(image, 5, images);

	imageDifferencev3(result, images);

	if (argc > 1) 
	{
		writePPM("flower_small.ppm", result);
	} else 
	{
		writeStreamPPM(stdout, result);
	}

	tmp       = images[2];
	images[2] = images[1];
	images[1] = tmp;

	blurImagev3(image, 8, images);

	imageDifferencev3(result, images);

	if (argc > 1) 
	{
		writePPM("flower_medium.ppm", result);
	} else 
	{
		writeStreamPPM(stdout, result);
	}
	
}	*/