#include <rtabmap/core/CameraModel.h>
#include <rtabmap/core/Parameters.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/core/SensorData.h>

int main(int argc, char ** argv)
{
	if(argc != 3)
	{
		return 1;
	}
	rtabmap::Rtabmap mapper;
	const rtabmap::ParametersMap parameters;
	mapper.init(parameters, argv[1]);
	const rtabmap::CameraModel camera(300, 300, 160, 120, rtabmap::CameraModel::opticalRotation(), 0, cv::Size(320, 240));
	cv::Mat image(240, 320, CV_8UC1);
	cv::RNG(42).fill(image, cv::RNG::UNIFORM, 0, 256);
	const cv::Mat depth(240, 320, CV_16UC1, cv::Scalar(2000));
	for(int id = 1; id <= 2; ++id)
	{
		if(!mapper.process(rtabmap::SensorData(image, depth, camera, id, double(id)),
				rtabmap::Transform(id - 1.0f, 0, 0, 0, 0, 0)))
		{
			return 2;
		}
	}
	mapper.close();
	mapper.init(parameters, argv[2]);
	mapper.close();
}
